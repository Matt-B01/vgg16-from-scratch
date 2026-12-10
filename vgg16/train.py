"""Training. Run with:  python -m vgg16.train --help"""

import argparse
import time

import torch
from torch import nn
from torch.utils.data import DataLoader

from vgg16.config import TrainConfig
from vgg16.data import make_loaders
from vgg16.model import count_parameters, vgg16_cifar
from vgg16.utils import (
    AverageMeter,
    CSVLogger,
    accuracy,
    get_device,
    load_checkpoint,
    save_checkpoint,
    set_seed,
)


def train_one_epoch(model: nn.Module, loader: DataLoader, optimizer, criterion, device) -> tuple[float, float]:
    """One pass over `loader`. Return (mean loss, mean accuracy).

    For each batch: move to device -> forward -> loss -> optimizer.zero_grad() -> backward -> step.
    Don't forget model.train(). Use AverageMeter for the running averages.
    """
    # TODO
    raise NotImplementedError


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, criterion, device) -> tuple[float, float]:
    """Return (mean loss, mean accuracy) without updating weights. Don't forget model.eval() (why does it matter here?)."""
    # TODO
    raise NotImplementedError


def overfit_one_batch(cfg: TrainConfig, steps: int = 300) -> None:
    """Sanity check: train on one fixed batch of 32 images until the loss is ~0.

    1. Take one batch from the train loader (no augmentation, dropout=0).
    2. Print the loss at step 0: should be about ln(10) = 2.30.
    3. Run `steps` optimisation steps (Adam lr 1e-3 is fine here), print the loss every 25 steps.
    If the loss doesn't go to ~0, something is wrong in the model or the loop.
    """
    # TODO
    raise NotImplementedError


def build_scheduler(cfg: TrainConfig, optimizer):
    """cosine: torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    step:   torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[50%, 75% of epochs], gamma=0.1)"""
    # TODO
    raise NotImplementedError


def train(cfg: TrainConfig, resume: str | None = None) -> None:
    set_seed(cfg.seed)
    device = get_device()
    print(f"device: {device}")

    train_loader, val_loader, _ = make_loaders(cfg)
    model = vgg16_cifar(batch_norm=cfg.batch_norm, dropout=cfg.dropout).to(device)
    print(f"parameters: {count_parameters(model):,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(), lr=cfg.lr, momentum=cfg.momentum, weight_decay=cfg.weight_decay
    )
    scheduler = build_scheduler(cfg, optimizer)
    logger = CSVLogger(
        f"runs/{cfg.name}/log.csv", ["epoch", "lr", "train_loss", "train_acc", "val_loss", "val_acc", "seconds"]
    )

    best_acc = 0.0
    start_epoch = 1
    if resume is not None:
        # TODO: load_checkpoint(resume, device), then load the model, optimizer and scheduler state dicts,
        #       and set start_epoch = ckpt["epoch"] + 1, best_acc = ckpt["best_acc"]
        raise NotImplementedError

    for epoch in range(start_epoch, cfg.epochs + 1):
        # TODO:
        #  - train_one_epoch, evaluate on val_loader, scheduler.step()
        #  - logger.log({...}) and print a one-line summary
        #  - if val_acc > best_acc: save_checkpoint(f"checkpoints/{cfg.name}/best.pt", ...)
        #  - always save checkpoints/{cfg.name}/last.pt (so you can resume)
        raise NotImplementedError


def parse_args() -> tuple[TrainConfig, argparse.Namespace]:
    p = argparse.ArgumentParser(description="Train VGG-16 on CIFAR-10")
    defaults = TrainConfig()
    p.add_argument("--name", default=defaults.name)
    p.add_argument("--epochs", type=int, default=defaults.epochs)
    p.add_argument("--batch-size", type=int, default=defaults.batch_size)
    p.add_argument("--lr", type=float, default=defaults.lr)
    p.add_argument("--weight-decay", type=float, default=defaults.weight_decay)
    p.add_argument("--dropout", type=float, default=defaults.dropout)
    p.add_argument("--scheduler", choices=["cosine", "step"], default=defaults.scheduler)
    p.add_argument("--no-bn", action="store_true", help="plain VGG-16 without BatchNorm")
    p.add_argument("--no-augment", action="store_true")
    p.add_argument("--subset", type=int, default=None, help="train on only N images (quick CPU runs)")
    p.add_argument("--num-workers", type=int, default=defaults.num_workers)
    p.add_argument("--seed", type=int, default=defaults.seed)
    p.add_argument("--resume", default=None, help="path to a last.pt checkpoint to continue from")
    p.add_argument("--overfit-batch", action="store_true", help="run the single-batch sanity check and exit")
    a = p.parse_args()
    cfg = TrainConfig(
        name=a.name, epochs=a.epochs, batch_size=a.batch_size, lr=a.lr, weight_decay=a.weight_decay,
        dropout=a.dropout, scheduler=a.scheduler, batch_norm=not a.no_bn, augment=not a.no_augment,
        subset=a.subset, num_workers=a.num_workers, seed=a.seed,
    )
    return cfg, a


if __name__ == "__main__":
    cfg, args = parse_args()
    start = time.time()
    if args.overfit_batch:
        overfit_one_batch(cfg)
    else:
        train(cfg, resume=args.resume)
    print(f"done in {time.time() - start:.0f}s")
