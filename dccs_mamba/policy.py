from collections import OrderedDict

import torch
from torch import nn
from torch.nn import functional as F

from .state import HIDDEN_SIZE, NavigationState


IMAGE_SIZE = 224


class Darknet(nn.Module):
    def __init__(self):
        super().__init__()
        self.module_list = nn.ModuleList()
        in_channels = 3

        def convolution(out_channels, kernel, stride=1):
            nonlocal in_channels
            index = len(self.module_list)
            self.module_list.append(nn.Sequential(OrderedDict((
                (f"conv_{index}", nn.Conv2d(in_channels, out_channels, kernel, stride, kernel // 2, bias=False)),
                (f"batch_norm_{index}", nn.BatchNorm2d(out_channels)),
                (f"leaky_{index}", nn.LeakyReLU()),
            ))))
            in_channels = out_channels

        convolution(32, 3)
        for channels, residuals in ((64, 1), (128, 2), (256, 8), (512, 8), (1024, 4)):
            convolution(channels, 3, stride=2)
            for _ in range(residuals):
                convolution(channels // 2, 1)
                convolution(channels, 3)
                self.module_list.append(nn.Identity())
        convolution(512, 1)

    def load_pretrained(self, checkpoint):
        weights = torch.load(checkpoint, map_location="cpu", weights_only=True)["model"]
        self.load_state_dict({name: weights[name] for name in self.state_dict()})

    def forward(self, images):
        outputs = []
        for layer in self.module_list:
            images = images + outputs[-3] if isinstance(layer, nn.Identity) else layer(images)
            outputs.append(images)
        return images


class LanguageGuidedPooling(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.visual_proj = nn.Linear(512, 1280)
        self.visual_norm = nn.LayerNorm(1280)
        self.query_norm = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, 12, kdim=1280, vdim=1280, batch_first=True, dropout=0.1)
        self.output_norm = nn.LayerNorm(width)
        self.mlp = nn.Sequential(
            nn.Linear(width, 2 * width), nn.GELU(), nn.Dropout(0.1), nn.Linear(2 * width, width),
        )

    def forward(self, features, context):
        regions = self.visual_norm(self.visual_proj(features.flatten(2).transpose(1, 2)))
        query = self.query_norm(context.unsqueeze(1))
        pooled, _ = self.attention(query, regions, regions, need_weights=False)
        return self.mlp(self.output_norm(pooled.squeeze(1) + context))


class DCCSMamba(nn.Module):
    def __init__(self, bert):
        super().__init__()
        self.bert = bert
        self.darknet = Darknet()
        self.pooling = LanguageGuidedPooling(HIDDEN_SIZE)
        self.heading_embedding = nn.Linear(2, HIDDEN_SIZE)
        self.state = NavigationState()
        self.navigation_head = nn.Sequential(
            nn.Linear(HIDDEN_SIZE, 256), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(256, 32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32, 4),
        )
        self.attention_head = nn.Sequential(nn.Linear(HIDDEN_SIZE, 64), nn.Dropout(0.2), nn.ReLU())

    def embed_observation(self, images, heading_degrees, dialog_context):
        visual = self.pooling(self.darknet(images), dialog_context)
        radians = torch.deg2rad(heading_degrees)
        heading = self.heading_embedding(torch.stack((radians.sin(), radians.cos()), dim=-1))
        return visual, heading

    def forward(self, language, language_mask, visual_history, heading_history, iteration=0):
        visual, heading, hcsr = self.state(language, language_mask, visual_history, heading_history, iteration)
        action = self.navigation_head(heading)
        saliency = self.attention_head(visual).reshape(-1, 1, 8, 8)
        saliency = F.interpolate(saliency, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False)
        return action, saliency, hcsr
