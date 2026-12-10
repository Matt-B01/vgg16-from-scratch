"""VGG-16: configuration "D" of Simonyan & Zisserman (2014).

Allowed: nn.Conv2d, nn.BatchNorm2d, nn.ReLU, nn.MaxPool2d, nn.Linear, nn.Dropout, nn.Sequential.
Not allowed: torchvision.models.
"""

import torch
from torch import nn

# Numbers are the output channels of a 3x3 conv (stride 1, padding 1). "M" is a 2x2 max-pool, stride 2.
VGG16_CFG: list[int | str] = [
    64, 64, "M",
    128, 128, "M",
    256, 256, 256, "M",
    512, 512, 512, "M",
    512, 512, 512, "M",
]


def make_features(cfg: list[int | str], in_channels: int = 3, batch_norm: bool = False) -> nn.Sequential:
    """Build the convolutional part of the network from a config list.

    For every int `c` in cfg: Conv2d(in -> c, kernel 3, padding 1) [+ BatchNorm2d(c)] + ReLU.
    For every "M": MaxPool2d(kernel 2, stride 2).

    Hint: keep a running `in_channels` and update it after each conv.
    Question to answer in your notes: why does padding=1 keep the spatial size unchanged?
    """
    # TODO
    raise NotImplementedError


class VGG16(nn.Module):
    """VGG-16.

    Args:
        num_classes: size of the output layer (1000 for ImageNet, 10 for CIFAR-10).
        in_channels: 3 for RGB.
        input_size: height/width of the (square) input image. Each of the 5 pools halves it,
            so the feature map entering the classifier is 512 x (input_size // 32) x (input_size // 32).
        classifier_width: hidden size of the two first FC layers (4096 in the paper).
        dropout: dropout probability after each of the two hidden FC layers.
        batch_norm: add BatchNorm2d after every conv (not in the original paper).
    """

    def __init__(
        self,
        num_classes: int = 1000,
        in_channels: int = 3,
        input_size: int = 224,
        classifier_width: int = 4096,
        dropout: float = 0.5,
        batch_norm: bool = False,
    ) -> None:
        super().__init__()
        # TODO 1: self.features = make_features(VGG16_CFG, in_channels, batch_norm)
        # TODO 2: compute the flattened size of the last feature map
        # TODO 3: self.classifier = nn.Sequential(
        #             Linear -> ReLU -> Dropout -> Linear -> ReLU -> Dropout -> Linear)
        # TODO 4: self._init_weights()
        raise NotImplementedError

    def _init_weights(self) -> None:
        """Initialise the weights.

        - Conv2d: nn.init.kaiming_normal_(w, mode="fan_out", nonlinearity="relu"), bias 0
        - BatchNorm2d: weight 1, bias 0
        - Linear: nn.init.normal_(w, 0, 0.01), bias 0

        Hint: loop over self.modules() and check isinstance.
        """
        # TODO
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, C, H, W) -> logits (B, num_classes). Remember to flatten between features and classifier."""
        # TODO
        raise NotImplementedError


def vgg16_imagenet(batch_norm: bool = False) -> VGG16:
    """The original network: 224x224 inputs, 1000 classes, 4096-wide classifier."""
    return VGG16(num_classes=1000, input_size=224, classifier_width=4096, batch_norm=batch_norm)


def vgg16_cifar(batch_norm: bool = True, dropout: float = 0.5, num_classes: int = 10) -> VGG16:
    """CIFAR-10 variant: 32x32 inputs, so a 512-wide classifier is plenty (and 4096 would massively overfit)."""
    return VGG16(
        num_classes=num_classes,
        input_size=32,
        classifier_width=512,
        dropout=dropout,
        batch_norm=batch_norm,
    )


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
