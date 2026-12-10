"""The model is correct when all of these pass. Parameter counts match torchvision's vgg16 / vgg16_bn."""

import torch
from torch import nn

from vgg16.model import count_parameters, vgg16_cifar, vgg16_imagenet


def _count(model: nn.Module, layer_type: type) -> int:
    return sum(isinstance(m, layer_type) for m in model.modules())


def test_imagenet_parameter_count():
    assert count_parameters(vgg16_imagenet()) == 138_357_544


def test_imagenet_bn_parameter_count():
    assert count_parameters(vgg16_imagenet(batch_norm=True)) == 138_365_992


def test_cifar_parameter_count():
    # 14,714,688 in the convs + 530,442 in the 512-512-10 classifier
    assert count_parameters(vgg16_cifar(batch_norm=False)) == 15_245_130


def test_layer_counts():
    model = vgg16_imagenet()
    assert _count(model, nn.Conv2d) == 13
    assert _count(model, nn.Linear) == 3          # 13 + 3 = 16 weight layers
    assert _count(model, nn.MaxPool2d) == 5


def test_batch_norm_layers():
    assert _count(vgg16_cifar(batch_norm=True), nn.BatchNorm2d) == 13
    assert _count(vgg16_cifar(batch_norm=False), nn.BatchNorm2d) == 0


def test_imagenet_output_shape():
    model = vgg16_imagenet().eval()
    with torch.no_grad():
        out = model(torch.randn(2, 3, 224, 224))
    assert out.shape == (2, 1000)


def test_cifar_output_shape():
    model = vgg16_cifar().eval()
    with torch.no_grad():
        out = model(torch.randn(4, 3, 32, 32))
    assert out.shape == (4, 10)


def test_cifar_feature_map_shape():
    model = vgg16_cifar().eval()
    with torch.no_grad():
        feats = model.features(torch.randn(4, 3, 32, 32))
    assert feats.shape == (4, 512, 1, 1)


def test_initial_loss_is_close_to_log_num_classes():
    torch.manual_seed(0)
    model = vgg16_cifar().eval()
    x, y = torch.randn(64, 3, 32, 32), torch.randint(0, 10, (64,))
    with torch.no_grad():
        loss = nn.functional.cross_entropy(model(x), y).item()
    assert abs(loss - torch.log(torch.tensor(10.0)).item()) < 0.3


def test_every_parameter_gets_a_gradient():
    model = vgg16_cifar()
    loss = model(torch.randn(4, 3, 32, 32)).sum()
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, name
