"""Plumbing: reproducibility, device, metrics, checkpoints, logging. Already written so you can focus on the model."""

import csv
import random
from pathlib import Path

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def accuracy(logits: torch.Tensor, targets: torch.Tensor) -> float:
    """Fraction of correct top-1 predictions."""
    return (logits.argmax(dim=1) == targets).float().mean().item()


class AverageMeter:
    """Running average weighted by batch size."""

    def __init__(self) -> None:
        self.sum = 0.0
        self.count = 0

    def update(self, value: float, n: int = 1) -> None:
        self.sum += value * n
        self.count += n

    @property
    def avg(self) -> float:
        return self.sum / max(self.count, 1)


def save_checkpoint(path: str | Path, model, optimizer, scheduler, epoch: int, best_acc: float, config: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "epoch": epoch,
            "best_acc": best_acc,
            "config": config,
        },
        path,
    )


def load_checkpoint(path: str | Path, map_location="cpu") -> dict:
    # weights_only=False because the file also holds optimizer/scheduler state and the config
    # (MultiStepLR, for example, stores a collections.Counter). Unpickling can run code:
    # only load checkpoints you created yourself.
    return torch.load(path, map_location=map_location, weights_only=False)


class CSVLogger:
    """Appends one row per epoch to a CSV file."""

    def __init__(self, path: str | Path, fieldnames: list[str]) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fieldnames = fieldnames
        if not self.path.exists():
            with self.path.open("w", newline="") as f:
                csv.DictWriter(f, fieldnames=fieldnames).writeheader()

    def log(self, row: dict) -> None:
        with self.path.open("a", newline="") as f:
            csv.DictWriter(f, fieldnames=self.fieldnames).writerow(row)
