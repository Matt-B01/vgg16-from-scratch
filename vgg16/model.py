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


def make_features(cfg, in_channels=3, batch_norm=False):
    layers: list[nn.Module] = []
    for v in cfg:
        if v == "M":
            layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        else:
            layers.append(nn.Conv2d(in_channels, v, kernel_size=3, padding=1))
            if batch_norm:
                layers.append(nn.BatchNorm2d(v))
            layers.append(nn.ReLU(inplace=True))
            in_channels = v          
    return nn.Sequential(*layers)
    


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
        self.features = make_features(VGG16_CFG, in_channels, batch_norm)

        spatial = input_size // 32                # 224 -> 7,   32 -> 1
        flat_dim = 512 * spatial * spatial        # 224 -> 25088, 32 -> 512

        self.classifier = nn.Sequential(
            nn.Linear(flat_dim, classifier_width),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(classifier_width, classifier_width),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(classifier_width, num_classes),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        """Initialise the weights.
        - Conv2d: nn.init.kaiming_normal_(w, mode="fan_out", nonlinearity="relu"), bias 0
        - BatchNorm2d: weight 1, bias 0
        - Linear: nn.init.normal_(w, 0, 0.01), bias 0
        """
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, C, H, W) -> logits (B, num_classes). Remember to flatten between features and classifier."""
            def forward(self, x):
        x = self.features(x)          # (B, 3, 32, 32)  -> (B, 512, 1, 1)
        x = torch.flatten(x, 1)       # (B, 512, 1, 1)  -> (B, 512)
        return self.classifier(x)     # (B, 512)        -> (B, 10)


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
