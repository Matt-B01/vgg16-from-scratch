"""CIFAR-10 pipeline written by hand: download, parse, augment, batch.

Allowed: urllib, tarfile, pickle, numpy, torch, torch.utils.data.
Not allowed: torchvision.datasets, torchvision.transforms.

Format of the python version of CIFAR-10 (https://www.cs.toronto.edu/~kriz/cifar.html):
each file `data_batch_1..5` / `test_batch` is a pickled dict with
  b"data":   uint8 array of shape (10000, 3072); each row is 1024 red, then 1024 green, then 1024 blue values
  b"labels": list of 10000 ints in 0..9
"""
import pickle
import tarfile
import urllib.request
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from pathlib import Path

import numpy as np
import torch

from vgg16.config import TrainConfig

CIFAR10_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
CLASSES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")


# ---------------------------------------------------------------- download & parse

def download_cifar10(root: str | Path = "data") -> Path:
    """Download and extract CIFAR-10 into `root` if not already there. Return the extracted folder
    (root / "cifar-10-batches-py").

    Hint: urllib.request.urlretrieve, then tarfile.open(..., "r:gz").extractall(root, filter="data").
    """
    def download_cifar10(root="data"):
    root = Path(root)
    folder = root / "cifar-10-batches-py"
    if folder.exists():                      # already done: skip
        return folder
    root.mkdir(parents=True, exist_ok=True)
    archive = root / "cifar-10-python.tar.gz"
    if not archive.exists():
        print(f"Downloading {CIFAR10_URL} (~163 MB) ...")
        urllib.request.urlretrieve(CIFAR10_URL, archive)
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(root, filter="data")
    return folder


    
    def load_cifar10_split(root, train):
        """Return (images, labels): images uint8 (N, 3, 32, 32), labels int64 (N,).
        
            Hint: pickle.load(f, encoding="bytes"), np.concatenate the 5 training batches, reshape(-1, 3, 32, 32).
            """
        folder = Path(root) / "cifar-10-batches-py"
        files = [f"data_batch_{i}" for i in range(1, 6)] if train else ["test_batch"]
        images, labels = [], []
        for name in files:
            with open(folder / name, "rb") as f:
                batch = pickle.load(f, encoding="bytes")
            images.append(batch[b"data"])        # (10000, 3072) uint8
            labels.extend(batch[b"labels"])
        images = np.concatenate(images).reshape(-1, 3, 32, 32)
        return images, np.array(labels, dtype=np.int64)


def compute_mean_std(images: np.ndarray) -> tuple[list[float], list[float]]:
    """Per-channel mean and std of uint8 images (N, 3, H, W), on the [0, 1] scale.
    Compute it on the training split only (why?)."""
    def compute_mean_std(images):
    mean, std = [], []
    for c in range(images.shape[1]):                       # one channel at a time
        ch = images[:, c].astype(np.float32) / 255.0
        mean.append(float(ch.mean()))
        std.append(float(ch.std()))
    return mean, std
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

    def __call__(self, x):
        if self.padding > 0:
            x = F.pad(x, (self.padding,) * 4)          
        _, h, w = x.shape
        top = torch.randint(0, h - self.size + 1, (1,)).item()
        left = torch.randint(0, w - self.size + 1, (1,)).item()
        return x[:, top:top + self.size, left:left + self.size]


class RandomHorizontalFlip:
    """Flip left-right with probability p. Hint: torch.flip(x, dims=[-1])."""

    def __init__(self, p: float = 0.5) -> None:
        self.p = p

    def __call__(self, x):
        if torch.rand(1).item() < self.p:
            return torch.flip(x, dims=[-1])     
        return x


class Normalize:
    """(x - mean) / std per channel. Hint: reshape mean/std to (C, 1, 1) so they broadcast."""

    def __init__(self, mean: list[float], std: list[float]) -> None:
        self.mean = torch.tensor(mean).view(-1, 1, 1)
        self.std = torch.tensor(std).view(-1, 1, 1)

    def __call__(self, x):
        return (x - self.mean) / self.std


# ---------------------------------------------------------------- dataset & loaders

class CIFAR10(Dataset):
    """Holds uint8 images in memory; __getitem__ returns (float tensor in [0, 1] after transform, int label)."""

    def __init__(self, images: np.ndarray, labels: np.ndarray, transform=None) -> None:
        self.images = images
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        x = torch.from_numpy(self.images[idx]).float() / 255.0    # uint8 (3,32,32) -> float [0, 1]
        if self.transform is not None:
            x = self.transform(x)
        return x, int(self.labels[idx])


def make_loaders(cfg):
    download_cifar10(cfg.data_dir)
    x_all, y_all = load_cifar10_split(cfg.data_dir, train=True)
    x_test, y_test = load_cifar10_split(cfg.data_dir, train=False)

    # fixed, seeded split: the same 5k validation images every run
    idx = np.random.default_rng(cfg.seed).permutation(len(x_all))
    n_train = len(idx) - cfg.val_size
    train_idx, val_idx = idx[:n_train], idx[n_train:]
    if cfg.subset is not None:
        train_idx = train_idx[:cfg.subset]

    x_train, y_train = x_all[train_idx], y_all[train_idx]
    x_val, y_val = x_all[val_idx], y_all[val_idx]

    normalize = Normalize(*compute_mean_std(x_train))
    if cfg.augment:
        train_tf = Compose([RandomCrop(32, padding=4), RandomHorizontalFlip(), normalize])
    else:
        train_tf = normalize
    eval_tf = normalize                      # never augment validation/test data

    kwargs = dict(
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=cfg.num_workers > 0,
    )
    train_loader = DataLoader(CIFAR10(x_train, y_train, train_tf), shuffle=True, **kwargs)
    val_loader = DataLoader(CIFAR10(x_val, y_val, eval_tf), shuffle=False, **kwargs)
    test_loader = DataLoader(CIFAR10(x_test, y_test, eval_tf), shuffle=False, **kwargs)
    return train_loader, val_loader, test_loader