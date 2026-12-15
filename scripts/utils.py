import math
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.optim import AdamW
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer

from .dataset import get_dataloader
from .model import CalorieModel


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def prepare_data(cfg):
    dish = pd.read_csv(cfg.DATA_DIR / "dish.csv")
    ingredients = pd.read_csv(cfg.DATA_DIR / "ingredients.csv")

    ingredient_map = ingredients.set_index("id")["ingr"].to_dict()

    dish["ingredients_text"] = dish["ingredients"].apply(
        lambda value: ", ".join(
            ingredient_map[int(item.split("_")[-1])]
            for item in value.split(";")
        )
    )

    train_full = dish[dish["split"] == "train"]

    train_df, val_df = train_test_split(
        train_full,
        test_size=0.15,
        random_state=cfg.SEED,
        stratify=pd.qcut(
            train_full["total_calories"],
            q=10,
            duplicates="drop"
        )
    )

    return train_df, val_df


def configure_encoders(model, finetune=False):
    model.image_encoder.requires_grad_(False)
    model.text_encoder.requires_grad_(False)

    if finetune:
        model.image_encoder.blocks[-1].requires_grad_(True)
        model.text_encoder.transformer.layer[-1].requires_grad_(True)


def get_optimizer(model, cfg):
    return AdamW([
        {"params": model.text_encoder.parameters(),
         "lr": cfg.TEXT_LR},
        {"params": model.image_encoder.parameters(),
         "lr": cfg.IMAGE_LR},
        {"params": model.text_projection.parameters(),
         "lr": cfg.CLASSIFIER_LR},
        {"params": model.image_projection.parameters(),
         "lr": cfg.CLASSIFIER_LR},
        {"params": model.classifier.parameters(),
         "lr": cfg.CLASSIFIER_LR}
    ], weight_decay=cfg.WEIGHT_DECAY)


def run_epoch(model, loader, criterion, device,
              optimizer=None, scaler=None, max_batches=None):

    training = optimizer is not None
    model.train(training)

    if training:
        model.image_encoder.eval()
        model.text_encoder.eval()

        if any(p.requires_grad for p in model.image_encoder.parameters()):
            model.image_encoder.blocks[-1].train()

        if any(p.requires_grad for p in model.text_encoder.parameters()):
            model.text_encoder.transformer.layer[-1].train()

    amp = scaler is not None and scaler.is_enabled()

    total_loss = 0.0
    squared_error = 0.0
    count = 0

    with torch.set_grad_enabled(training):
        for step, batch in enumerate(loader):
            if max_batches is not None and step >= max_batches:
                break

            image = batch["image"].to(device)
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            target = batch["target"].to(device)

            if training:
                optimizer.zero_grad(set_to_none=True)

            with torch.autocast(device_type=device.type, enabled=amp):
                predictions = model(image, input_ids, attention_mask)
                loss = criterion(predictions, target)

            if training:
                if scaler is not None and scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

            total_loss += loss.item() * target.numel()
            squared_error += (
                (predictions.detach().float() - target) ** 2
            ).sum().item()

            count += target.numel()

    if count == 0:
        raise ValueError("DataLoader не содержит примеров")

    return {
        "mae": total_loss / count,
        "rmse": (squared_error / count) ** 0.5
    }


def train(cfg):
    set_seed(cfg.SEED)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    train_df, val_df = prepare_data(cfg)
    tokenizer = AutoTokenizer.from_pretrained(cfg.TEXT_MODEL)

    loader_kwargs = {
        "images_dir": cfg.IMAGES_DIR,
        "tokenizer": tokenizer,
        "batch_size": cfg.BATCH_SIZE,
        "image_size": cfg.IMAGE_SIZE,
        "max_length": cfg.MAX_LENGTH,
        "num_workers": cfg.NUM_WORKERS
    }

    train_loader = get_dataloader(
        train_df, training=True, **loader_kwargs
    )
    val_loader = get_dataloader(val_df, **loader_kwargs)

    model = CalorieModel(
        image_model=cfg.IMAGE_MODEL,
        text_model=cfg.TEXT_MODEL,
        hidden_dim=cfg.HIDDEN_DIM,
        dropout=cfg.DROPOUT
    ).to(device)

    criterion = nn.L1Loss()

    scaler = torch.amp.GradScaler(  # pyright: ignore[reportPrivateImportUsage]
        "cuda",
        enabled=cfg.USE_AMP and device.type == "cuda"
    )

    cfg.MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    cfg.METRICS_DIR.mkdir(parents=True, exist_ok=True)

    history = []
    best_mae = float("inf")

    stages = [
        ("frozen", cfg.FROZEN_EPOCHS),
        ("finetune", cfg.FINETUNE_EPOCHS)
    ]

    for stage, epochs in stages:
        if stage == "finetune" and best_mae < float("inf"):
            model.load_state_dict(
                torch.load(cfg.MODEL_PATH, map_location=device, weights_only=True)
            )

        configure_encoders(model, finetune=stage == "finetune")
        optimizer = get_optimizer(model, cfg)

        stage_best = float("inf")
        patience = 0

        for epoch in range(1, epochs + 1):
            train_metrics = run_epoch(
                model, train_loader, criterion,
                device, optimizer, scaler
            )

            val_metrics = run_epoch(
                model, val_loader, criterion, device
            )

            val_mae = val_metrics["mae"]

            history.append({
                "stage": stage,
                "epoch": epoch,
                "train_mae": train_metrics["mae"],
                "val_mae": val_mae,
                "train_rmse": train_metrics["rmse"],
                "val_rmse": val_metrics["rmse"]
            })

            print(
                f"{stage} | Epoch {epoch}/{epochs} | "
                f"Train MAE: {train_metrics['mae']:.2f} | "
                f"Val MAE: {val_mae:.2f} | "
                f"Val RMSE: {val_metrics['rmse']:.2f}"
            )

            if math.isfinite(val_mae) and val_mae < best_mae:
                best_mae = val_mae
                torch.save(model.state_dict(), cfg.MODEL_PATH)

            pd.DataFrame(history).to_csv(
                cfg.METRICS_DIR / "history.csv", index=False
            )

            if val_mae < stage_best:
                stage_best = val_mae
                patience = 0
            else:
                patience += 1

            if patience >= cfg.PATIENCE:
                print("Early stopping")
                break

    if best_mae == float("inf"):
        raise RuntimeError("Не удалось получить конечное значение validation MAE")

    model.load_state_dict(
        torch.load(cfg.MODEL_PATH, map_location=device, weights_only=True)
    )

    return model, pd.DataFrame(history)
