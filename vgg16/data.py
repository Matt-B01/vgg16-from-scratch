"""CIFAR-10 pipeline written by hand: download, parse, augment, batch.

Allowed: urllib, tarfile, pickle, numpy, torch, torch.utils.data.
Not allowed: torchvision.datasets, torchvision.transforms.

Format of the python version of CIFAR-10 (https://www.cs.toronto.edu/~kriz/cifar.html):
each file `data_batch_1..5` / `test_batch` is a pickled dict with
  b"data":   uint8 array of shape (10000, 3072); each row is 1024 red, then 1024 green, then 1024 blue values
  b"labels": list of 10000 ints in 0..9
"""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from vgg16.config import TrainConfig

CIFAR10_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
CLASSES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")


# ---------------------------------------------------------------- download & parse

def download_cifar10(root: str | Path = "data") -> Path:
    """Download and extract CIFAR-10 into `root` if not already there. Return the extracted folder
    (root / "cifar-10-batches-py").

    Hint: urllib.request.urlretrieve, then tarfile.open(..., "r:gz").extractall(root, filter="data").
    """
    # TODO
    raise NotImplementedError


def load_cifar10_split(root: str | Path, train: bool) -> tuple[np.ndarray, np.ndarray]:
    """Return (images, labels): images uint8 (N, 3, 32, 32), labels int64 (N,).

    Hint: pickle.load(f, encoding="bytes"), np.concatenate the 5 training batches, reshape(-1, 3, 32, 32).
    """
    # TODO
    raise NotImplementedError


def compute_mean_std(images: np.ndarray) -> tuple[list[float], list[float]]:
    """Per-channel mean and std of uint8 images (N, 3, H, W), on the [0, 1] scale.
    Compute it on the training split only (why?)."""
    # TODO
    raise NotImplementedError


# ---------------------------------------------------------------- transforms
# Every transform takes and returns a float tensor of shape (C, H, W).

class Compose:
    def __init__(self, transforms: list) -> None:
        self.transforms = transforms

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        for t in self.transforms:
            x = t(x)
        return x


class RandomCrop:
    """Zero-pad by `padding` on each side, then take a random `size` x `size` crop.
    Hint: torch.nn.functional.pad, torch.randint."""

    def __init__(self, size: int, padding: int = 0) -> None:
        self.size = size
        self.padding = padding

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        # TODO
        raise NotImplementedError


class RandomHorizontalFlip:
    """Flip left-right with probability p. Hint: torch.flip(x, dims=[-1])."""

    def __init__(self, p: float = 0.5) -> None:
        self.p = p

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        # TODO
        raise NotImplementedError


class Normalize:
    """(x - mean) / std per channel. Hint: reshape mean/std to (C, 1, 1) so they broadcast."""

    def __init__(self, mean: list[float], std: list[float]) -> None:
        self.mean = torch.tensor(mean).view(-1, 1, 1)
        self.std = torch.tensor(std).view(-1, 1, 1)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        # TODO
        raise NotImplementedError


# ---------------------------------------------------------------- dataset & loaders

class CIFAR10(Dataset):
    """Holds uint8 images in memory; __getitem__ returns (float tensor in [0, 1] after transform, int label)."""

    def __init__(self, images: np.ndarray, labels: np.ndarray, transform=None) -> None:
        self.images = images
        self.labels = labels
        self.transform = transform

    def __len__(self) -> int:
        # TODO
        raise NotImplementedError

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        # TODO: convert to float in [0, 1], apply self.transform if any
        raise NotImplementedError


def make_loaders(cfg: TrainConfig) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Return (train, val, test) DataLoaders.

    Steps:
    1. download_cifar10, load both splits
    2. shuffle the 50k training indices with a seeded np.random.default_rng(cfg.seed),
       keep the last cfg.val_size for validation (optionally only cfg.subset for training)
    3. mean/std from the training part only
    4. train transform: RandomCrop(32, 4) + RandomHorizontalFlip + Normalize (only Normalize if not cfg.augment)
       val/test transform: Normalize only
    5. DataLoader(shuffle=True only for train, cfg.batch_size, cfg.num_workers)
    """
    # TODO
    raise NotImplementedError
