import torch
import torch.nn as nn
import timm

from transformers import AutoModel
from typing import cast


class CalorieModel(nn.Module):
    def __init__(
        self,
        image_model="efficientnet_b0",
        text_model="distilbert-base-uncased",
        hidden_dim=256,
        dropout=0.2
    ):
        super().__init__()

        self.image_encoder = timm.create_model(
            image_model,
            pretrained=True,
            num_classes=0
        )

        self.text_encoder = AutoModel.from_pretrained(
            text_model,
            use_kernels=False,
        )

        self.image_projection = nn.Sequential(
            nn.Linear(cast(int, self.image_encoder.num_features), hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU()
        )

        self.text_projection = nn.Sequential(
            nn.Linear(self.text_encoder.config.hidden_size, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU()
        )

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, image, input_ids, attention_mask):
        image_features = self.image_encoder(image)

        text_output = self.text_encoder(
            input_ids=input_ids,
            attention_mask=attention_mask
        ).last_hidden_state

        mask = attention_mask.unsqueeze(-1)
        text_features = (text_output * mask).sum(dim=1)
        text_features = text_features / mask.sum(dim=1).clamp(min=1)

        image_features = self.image_projection(image_features)
        text_features = self.text_projection(text_features)

        features = torch.cat(
            [image_features, text_features], dim=1
        )

        return self.classifier(features).squeeze(-1)
