"""Data tests. The transform tests use random tensors; the CIFAR tests run only once data/ is downloaded."""

from pathlib import Path

import numpy as np
import pytest
import torch

from vgg16.data import (
    CIFAR10,
    Normalize,
    RandomCrop,
    RandomHorizontalFlip,
    compute_mean_std,
    load_cifar10_split,
)

CIFAR_DIR = Path("data/cifar-10-batches-py")
needs_cifar = pytest.mark.skipif(not CIFAR_DIR.exists(), reason="CIFAR-10 not downloaded yet")


def test_random_crop_keeps_shape():
    x = torch.rand(3, 32, 32)
    assert RandomCrop(32, padding=4)(x).shape == (3, 32, 32)


def test_random_crop_without_padding_is_identity():
    x = torch.rand(3, 32, 32)
    assert torch.equal(RandomCrop(32, padding=0)(x), x)


def test_random_crop_values_come_from_image_or_padding():
    x = torch.rand(3, 32, 32) + 1.0          # all values in [1, 2), padding is 0
    out = RandomCrop(32, padding=4)(x)
    assert ((out == 0) | (out >= 1)).all()


def test_flip_always_and_never():
    x = torch.rand(3, 32, 32)
    assert torch.equal(RandomHorizontalFlip(p=1.0)(x), torch.flip(x, dims=[-1]))
    assert torch.equal(RandomHorizontalFlip(p=0.0)(x), x)


def test_normalize():
    x = torch.full((3, 4, 4), 0.5)
    out = Normalize(mean=[0.5, 0.5, 0.5], std=[0.25, 0.25, 0.25])(x)
    assert torch.allclose(out, torch.zeros_like(out))


def test_compute_mean_std_constant_image():
    images = np.full((10, 3, 8, 8), 255, dtype=np.uint8)
    mean, std = compute_mean_std(images)
    assert np.allclose(mean, [1.0, 1.0, 1.0])
    assert np.allclose(std, [0.0, 0.0, 0.0])


def test_dataset_item():
    images = np.random.randint(0, 256, size=(5, 3, 32, 32), dtype=np.uint8)
    labels = np.arange(5)
    ds = CIFAR10(images, labels)
    x, y = ds[2]
    assert len(ds) == 5
    assert x.dtype == torch.float32 and x.shape == (3, 32, 32)
    assert 0.0 <= x.min() and x.max() <= 1.0
    assert y == 2


@needs_cifar
def test_cifar_split_shapes():
    x_train, y_train = load_cifar10_split("data", train=True)
    x_test, y_test = load_cifar10_split("data", train=False)
    assert x_train.shape == (50_000, 3, 32, 32) and x_train.dtype == np.uint8
    assert x_test.shape == (10_000, 3, 32, 32)
    assert set(np.unique(y_train)) == set(range(10))
    assert np.bincount(y_test).tolist() == [1000] * 10
