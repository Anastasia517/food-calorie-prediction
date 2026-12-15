import os

import numpy as np
from PIL import Image

from torch.utils.data import Dataset, DataLoader

import albumentations as A
from albumentations.pytorch import ToTensorV2
from albumentations.core.composition import TransformType


def get_transforms(image_size=224, training=False):
    transforms: list[TransformType] = [
        A.Resize(image_size, image_size)
    ]

    if training:
        transforms.extend([
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomBrightnessContrast(
                brightness_limit=0.15,
                contrast_limit=0.15,
                p=0.3
            )
        ])

    transforms.extend([
        A.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225)
        ),
        ToTensorV2()
    ])

    return A.Compose(transforms)


class DishDataset(Dataset):
    def __init__(self, df, images_dir, tokenizer,
                 image_size=224, max_length=128, training=False):
        self.df = df.reset_index(drop=True)
        self.images_dir = images_dir
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.transforms = get_transforms(image_size, training)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        img_path = os.path.join(
            self.images_dir, row["dish_id"], "rgb.png"
        )

        with Image.open(img_path) as img:
            image = np.array(img.convert("RGB"))

        image = self.transforms(image=image)["image"]

        tokens = self.tokenizer(
            row["ingredients_text"],
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt"
        )

        return {
            "image": image,
            "input_ids": tokens["input_ids"].squeeze(0),
            "attention_mask": tokens["attention_mask"].squeeze(0),
            "target": np.float32(row["total_calories"])
        }


def get_dataloader(df, images_dir, tokenizer,
                   batch_size=4, image_size=224,
                   max_length=128, training=False,
                   num_workers=0):

    dataset = DishDataset(
        df=df,
        images_dir=images_dir,
        tokenizer=tokenizer,
        image_size=image_size,
        max_length=max_length,
        training=training
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=training,
        num_workers=num_workers
    )
