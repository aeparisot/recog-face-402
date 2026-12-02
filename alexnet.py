"""
AlexNet + ArcFace for facial recognition on Celebrity Faces
Usage:
    python alexnet.py                      
"""
import argparse
import importlib
import math
import os
import sys
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import models
from PIL import Image

from unpack_data import run_extraction

np.random.seed(42)
torch.manual_seed(42)

from preprocessing import train_transform, test_transform

folds = 10
batch_size = 32
epochs = 10
lr = 1e-4

emb_dim = 512
arcface_scale = 30.0

def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():  # Apple Silicon GPU
        return "mps"
    return "cpu"

@dataclass
class run_config:
    """settings for the run"""
    # tuning needed
    
    seed: int = 42
    num_folds: int = 10
    batch_size: int = 32
    epochs: int = 10
    learning_rate: float = 1e-4
    freeze_features: bool = False  # True = only train the classifier layers and the embedding

    embedding_dim: int = 512  # size of the face embedding
    arcface_scale: float = 30.0  # s: radius of the hypersphere the cosines are scaled to
    arcface_margin: float = 0.5  # m: angular margin in radians (TODO: try ~0.2-0.3 if training does not converge)

    device: str = field(default_factory=pick_device)


class FaceDataset(Dataset):
    """turn (image, celeb) into (tensor, index)"""

    def __init__(self, rows, class_to_idx, transform):
        self.paths = rows[:, 0]
        self.labels = np.array([class_to_idx[name] for name in rows[:, 1]])
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        image = Image.open(self.paths[idx]).convert("RGB")
        return self.transform(image), int(self.labels[idx])

class AlexNetEmbedder(nn.Module):
    """Pretrained AlexNet whose last layer outputs a face embedding instead of 1000 ImageNet scores."""

    def __init__(self, config):
        super().__init__()
        self.backbone = models.alexnet(weights=models.AlexNet_Weights.IMAGENET1K_V1)

        if config.freeze_features:
            for param in self.backbone.features.parameters():
                param.requires_grad = False

        # replace the last layer (4096 -> 1000 classes) with 4096 -> embedding
        self.backbone.classifier[6] = nn.Linear(self.backbone.classifier[6].in_features, config.embedding_dim)
        self.bn = nn.BatchNorm1d(config.embedding_dim)  # common in ArcFace models, stabilizes the embedding

    def forward(self, images):
        return self.bn(self.backbone(images))

