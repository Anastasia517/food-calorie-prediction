from dataclasses import dataclass
from pathlib import Path


@dataclass
class Config:
    SEED: int = 42

    DATA_DIR: Path = Path("data")
    IMAGES_DIR: Path = Path("data/images")
    CHECKPOINT_DIR: Path = Path("artifacts/checkpoints")
    METRICS_DIR: Path = Path("artifacts/metrics")

    IMAGE_MODEL: str = "efficientnet_b0"
    TEXT_MODEL: str = "distilbert-base-uncased"

    IMAGE_SIZE: int = 224
    MAX_LENGTH: int = 128
    HIDDEN_DIM: int = 256
    DROPOUT: float = 0.2

    BATCH_SIZE: int = 4
    NUM_WORKERS: int = 0

    IMAGE_LR: float = 1e-5
    TEXT_LR: float = 1e-5
    CLASSIFIER_LR: float = 1e-3
    WEIGHT_DECAY: float = 1e-4

    FROZEN_EPOCHS: int = 10
    FINETUNE_EPOCHS: int = 15
    PATIENCE: int = 4

    TARGET_MAE: float = 50.0
    USE_AMP: bool = True

    MODEL_PATH: Path = Path("artifacts/checkpoints/best_model.pt")
