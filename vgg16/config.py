"""Training configuration. Every run is fully described by one TrainConfig."""

from dataclasses import asdict, dataclass


@dataclass
class TrainConfig:
    name: str = "vgg16_bn"          # run name: logs go to runs/<name>, checkpoints to checkpoints/<name>
    data_dir: str = "data"
    seed: int = 42

    # model
    batch_norm: bool = True
    dropout: float = 0.5

    # optimisation (the paper: SGD, momentum 0.9, weight decay 5e-4, lr 1e-2)
    epochs: int = 100
    batch_size: int = 128
    lr: float = 0.05
    momentum: float = 0.9
    weight_decay: float = 5e-4
    scheduler: str = "cosine"       # "cosine" or "step"

    # data
    val_size: int = 5000
    augment: bool = True
    num_workers: int = 2
    subset: int | None = None       # use only N training images (for quick CPU runs)

    def to_dict(self) -> dict:
        return asdict(self)
