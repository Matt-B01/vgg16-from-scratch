# VGG-16 from scratch in PyTorch

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/your-username/vgg16-from-scratch/blob/main/notebooks/train_colab.ipynb)

An implementation of VGG-16 (Simonyan & Zisserman, 2014) written from basic PyTorch
building blocks, with a hand-written CIFAR-10 data pipeline, training loop and evaluation.
No `torchvision.models`, `torchvision.datasets` or `torchvision.transforms`.

> Work in progress. See [ROADMAP.md](ROADMAP.md).

## Project structure

```
vgg16/
  config.py     training hyperparameters (dataclass)
  model.py      VGG-16 architecture
  data.py       CIFAR-10 download, parsing, augmentation, DataLoaders
  train.py      training loop, sanity checks, CLI entry point
  evaluate.py   test accuracy, confusion matrix, plots
  utils.py      seeding, device, checkpoints, logging
tests/          shape, parameter-count and data tests
notebooks/      train_colab.ipynb: runs the training on a free Colab GPU
docs/notes.md   notes on the paper
results/        logs and plots of finished runs (committed)
runs/           working output of each run (not committed)
```

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (source .venv/bin/activate on Linux/macOS)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

pytest                                     # run the tests
python -m vgg16.train --overfit-batch      # sanity check
python -m vgg16.train --epochs 100 --name vgg16_bn
python -m vgg16.evaluate --checkpoint checkpoints/vgg16_bn/best.pt
```

## Training on a GPU

Code is written and tested locally; full training runs on Google Colab with
[notebooks/train_colab.ipynb](notebooks/train_colab.ipynb) (click the badge above).
The notebook clones this repo, runs the tests, trains, evaluates, and saves checkpoints
to Google Drive. Finished logs and plots are copied into `results/<run_name>/`.

## Architecture

| Block | Layers | Output (CIFAR, 32x32 input) |
|-------|--------|-----------------------------|
| 1 | 2 x conv3-64, maxpool | 64 x 16 x 16 |
| 2 | 2 x conv3-128, maxpool | 128 x 8 x 8 |
| 3 | 3 x conv3-256, maxpool | 256 x 4 x 4 |
| 4 | 3 x conv3-512, maxpool | 512 x 2 x 2 |
| 5 | 3 x conv3-512, maxpool | 512 x 1 x 1 |
| Classifier | FC-512, FC-512, FC-10 | 10 |

ImageNet version (224x224 input, FC-4096, FC-4096, FC-1000): 138,357,544 parameters.

## Results

| Model | Augmentation | Test accuracy |
|-------|--------------|---------------|
| VGG-16 | | TODO |
| VGG-16 + BatchNorm | | TODO |

## References

K. Simonyan, A. Zisserman. *Very Deep Convolutional Networks for Large-Scale Image Recognition.* ICLR 2015. arXiv:1409.1556
