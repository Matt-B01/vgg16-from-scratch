"""Evaluation and plots. Run with:  python -m vgg16.evaluate --checkpoint checkpoints/<name>/best.pt"""

import argparse
from pathlib import Path

import numpy as np
import torch


def confusion_matrix(preds: np.ndarray, targets: np.ndarray, num_classes: int) -> np.ndarray:
    """cm[i, j] = number of images of true class i predicted as class j. Hint: np.add.at."""
    # TODO
    raise NotImplementedError


@torch.no_grad()
def predict(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    """Return (predictions, targets) for the whole loader as numpy arrays."""
    # TODO
    raise NotImplementedError


def plot_confusion_matrix(cm: np.ndarray, class_names, out_path: str | Path) -> None:
    """matplotlib imshow of the row-normalised matrix, class names on both axes, counts in the cells."""
    # TODO
    raise NotImplementedError


def plot_training_curves(log_csv: str | Path, out_path: str | Path) -> None:
    """Two subplots from runs/<name>/log.csv: loss (train vs val) and accuracy (train vs val) per epoch.
    Hint: np.genfromtxt(log_csv, delimiter=",", names=True)."""
    # TODO
    raise NotImplementedError


def plot_misclassified(model, loader, device, class_names, out_path: str | Path, n: int = 16) -> None:
    """Grid of n test images the model gets wrong, titled 'true / predicted'. Undo Normalize before showing."""
    # TODO
    raise NotImplementedError


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    args = p.parse_args()
    # TODO:
    #  1. load_checkpoint, rebuild TrainConfig(**ckpt["config"]) and the model, load_state_dict
    #  2. make_loaders(cfg) -> test loader; predict; print test accuracy and per-class accuracy
    #  3. save the confusion matrix, training curves and misclassified grid into runs/<name>/
    raise NotImplementedError


if __name__ == "__main__":
    main()
