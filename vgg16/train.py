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


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    loss_meter, acc_meter = AverageMeter(), AverageMeter()
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)

        logits = model(x)                       # forward
        loss = criterion(logits, y)

        optimizer.zero_grad(set_to_none=True)   # clear last batch's gradients
        loss.backward()                         # compute new gradients
        optimizer.step()                        # update the weights

        n = y.size(0)
        loss_meter.update(loss.item(), n)
        acc_meter.update(accuracy(logits, y), n)
    return loss_meter.avg, acc_meter.avg


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    loss_meter, acc_meter = AverageMeter(), AverageMeter()
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        logits = model(x)
        n = y.size(0)
        loss_meter.update(criterion(logits, y).item(), n)
        acc_meter.update(accuracy(logits, y), n)
    return loss_meter.avg, acc_meter.avg


def overfit_one_batch(cfg, steps=300):
    set_seed(cfg.seed)
    device = get_device()
    cfg = replace(cfg, augment=False, batch_size=32, num_workers=0)

    train_loader, _, _ = make_loaders(cfg)
    x, y = next(iter(train_loader))              
    x, y = x.to(device), y.to(device)

    model = vgg16_cifar(batch_norm=cfg.batch_norm, dropout=0.0).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    model.train()
    for step in range(steps + 1):
        logits = model(x)
        loss = criterion(logits, y)
        if step % 25 == 0:
            print(f"step {step:4d}  loss {loss.item():.4f}  acc {accuracy(logits, y):.2f}")
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


def build_scheduler(cfg, optimizer):
    if cfg.scheduler == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    if cfg.scheduler == "step":
        milestones = [int(cfg.epochs * 0.5), int(cfg.epochs * 0.75)]
        return torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=milestones, gamma=0.1)
    raise ValueError(f"unknown scheduler: {cfg.scheduler}")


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
        ckpt = load_checkpoint(resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if ckpt["scheduler"] is not None:
            scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = ckpt["epoch"] + 1
        best_acc = ckpt["best_acc"]
        print(f"resumed from {resume}, continuing at epoch {start_epoch}")
    for epoch in range(start_epoch, cfg.epochs + 1):
        t0 = time.time()
        lr = optimizer.param_groups[0]["lr"]          # the lr used during this epoch

        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        scheduler.step()
        seconds = time.time() - t0

        logger.log({
            "epoch": epoch, "lr": lr,
            "train_loss": round(train_loss, 4), "train_acc": round(train_acc, 4),
            "val_loss": round(val_loss, 4), "val_acc": round(val_acc, 4),
            "seconds": round(seconds, 1),
        })
        print(f"epoch {epoch:3d}/{cfg.epochs} | lr {lr:.4f} | "
              f"train {train_loss:.3f} / {train_acc:.3f} | "
              f"val {val_loss:.3f} / {val_acc:.3f} | {seconds:.0f}s")

        if val_acc > best_acc:
            best_acc = val_acc
            save_checkpoint(f"checkpoints/{cfg.name}/best.pt", model, optimizer, scheduler,
                            epoch, best_acc, cfg.to_dict())
        save_checkpoint(f"checkpoints/{cfg.name}/last.pt", model, optimizer, scheduler,
                        epoch, best_acc, cfg.to_dict())

    print(f"best val accuracy: {best_acc:.4f}")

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
