"""Manifest-driven image loading for the source and target protocols."""

import random

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as tf

from src.common import ROOT


class Crops(Dataset):
    """Load native thermal images with aspect-preserving padding."""

    def __init__(self, rows: pd.DataFrame, config: dict, augment: bool = False):
        self.rows = rows.reset_index(drop=True)
        self.paths = self.rows.path.tolist()
        self.labels = self.rows.label.tolist()
        self.size = config["size"]
        self.mean = config["mean"]
        self.std = config["std"]
        self.flip = config["seeded_horizontal_flip"] if augment else 0.0

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        with Image.open(ROOT / self.paths[index]) as image:
            im = image.convert("RGB")
            scale = self.size / max(im.size)
            width, height = (max(1, round(d * scale)) for d in im.size)
            im = im.resize((width, height), Image.Resampling.BILINEAR)
            tensor = tf.normalize(tf.to_tensor(im), self.mean, self.std)
        canvas = torch.zeros(3, self.size, self.size)
        x, y = (self.size - width) // 2, (self.size - height) // 2
        canvas[:, y : y + height, x : x + width] = tensor
        if self.flip and random.random() < self.flip:
            canvas = canvas.flip([-1])
        return canvas, self.labels[index]


def loader(rows: pd.DataFrame, config: dict, *, train: bool = False) -> DataLoader:
    """Create a seeded loader. Only training can request random augmentation."""
    return DataLoader(
        Crops(rows, config, augment=train),
        batch_size=config["batch"],
        shuffle=train,
        num_workers=config["workers"],
        generator=torch.Generator().manual_seed(config["seed"]),
    )
