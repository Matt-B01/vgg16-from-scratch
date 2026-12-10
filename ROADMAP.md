# Roadmap

Work through the phases in order. Each phase ends with something you can check
(a passing test, a number, a plot), so you always know whether you're done.

Ground rules for "from scratch":
- Allowed: `torch`, `torch.nn` building blocks (`nn.Conv2d`, `nn.Linear`, `nn.MaxPool2d`, ...),
  `torch.utils.data`, `numpy`, `matplotlib`, the Python standard library.
- Not allowed in the main code: `torchvision.models`, `torchvision.datasets`,
  `torchvision.transforms`, Lightning, timm. (Use them afterwards only to compare.)

---

## Phase 0: Setup
- [ ] Create a virtual env and install the requirements
      (`pip install torch --index-url https://download.pytorch.org/whl/cpu`, then `pip install -r requirements.txt`)
- [ ] `git init`, first commit, create the GitHub repo and push
- [ ] Run `pytest`: everything should fail with `NotImplementedError`. That's your to-do list.

## Phase 1: Read the paper
Simonyan & Zisserman (2014), *Very Deep Convolutional Networks for Large-Scale Image Recognition*, arXiv:1409.1556.
Write down in `docs/notes.md`, in your own words:
- [ ] Table 1, column D: the exact layer list of VGG-16
- [ ] Why stacks of 3x3 convs instead of one 7x7 (receptive field, parameter count, extra non-linearities)
- [ ] Training setup: SGD, momentum 0.9, weight decay 5e-4, dropout 0.5, lr 1e-2 divided by 10 on plateau, batch 256
- [ ] How they initialised the deep nets (they trained the shallow net A first). Why that was a problem in 2014
      and what fixes it today (Kaiming init, BatchNorm)

## Phase 2: The model (`vgg16/model.py`)
- [ ] `make_features`: 13 conv layers + 5 max-pools from `VGG16_CFG`
- [ ] `VGG16.__init__`: features + classifier (3 fully connected layers)
- [ ] `_init_weights`: Kaiming normal for convs, small normal for linears, zero biases
- [ ] `forward`
- [ ] **Check:** `pytest tests/test_model.py` passes. The ImageNet version must have exactly **138,357,544** parameters.
- [ ] Compute by hand where those parameters live (about 90% are in the first FC layer: 25088 x 4096).
      Put this table in the README.

## Phase 3: The data pipeline (`vgg16/data.py`)
- [ ] Download and extract CIFAR-10 with `urllib` + `tarfile`
- [ ] Parse the pickled batches with `numpy` into `(N, 3, 32, 32)` uint8 arrays
- [ ] Compute the per-channel mean and std of the training set yourself
- [ ] Write the transforms: `RandomCrop(32, padding=4)`, `RandomHorizontalFlip`, `Normalize`
- [ ] `CIFAR10` `Dataset` class and `make_loaders` (45k train / 5k val / 10k test, fixed seed)
- [ ] **Check:** `pytest tests/test_data.py` passes; plot a grid of 16 augmented images with their labels

## Phase 4: Sanity checks (don't skip this phase)
- [ ] Loss at initialisation is about `ln(10) = 2.30` for 10 classes
- [ ] Overfit a single batch of 32 images: loss should go to about 0 within a few hundred steps
      (`python -m vgg16.train --overfit-batch`). If it doesn't, there's a bug in the model or the loop.
- [ ] Time one training epoch on CPU so you know what is realistic locally

## Phase 5: Training loop (`vgg16/train.py`)
- [ ] `train_one_epoch` and `evaluate`
- [ ] SGD + momentum + weight decay, learning-rate schedule (step or cosine)
- [ ] Log every epoch to `runs/<name>/log.csv`, save the best checkpoint by val accuracy
- [ ] Resume from a checkpoint
- [ ] **Check:** a short run (2-3 epochs, small subset) on CPU shows val accuracy going up

## Phase 6: Full training on a GPU
This machine has no NVIDIA GPU, so use Google Colab (free) with `notebooks/train_colab.ipynb`.
- [ ] Replace `your-username` in the notebook and in the README badge, push
- [ ] Open the notebook in Colab, select a T4 GPU, set `GITHUB_USER`, Run all
- [ ] Implement `--resume` in `train.py` so a Colab disconnect doesn't cost you the run
- [ ] Target: about **92-94% test accuracy** for VGG-16 with BatchNorm and augmentation on CIFAR-10
- [ ] Copy `log.csv` and the plots from Google Drive into `results/<run_name>/` and commit them

## Phase 7: Evaluation (`vgg16/evaluate.py`)
- [ ] Test accuracy (touch the test set only once, at the end)
- [ ] Confusion matrix computed with numpy, plotted with matplotlib
- [ ] Per-class accuracy and a grid of misclassified images
- [ ] Training curves (loss and accuracy, train vs val)

## Phase 8: Experiments (this is what makes the repo stand out)
Run each with the same seed and budget, and put the results in a table:
- [ ] With vs without BatchNorm (does plain VGG-16 train at all from scratch with your init?)
- [ ] With vs without data augmentation
- [ ] Dropout 0.5 vs 0
- [ ] Kaiming init vs PyTorch default init

## Phase 9: Stretch goals (pick any)
- [ ] Faithful version: train at 224x224 on Imagenette (10-class subset of ImageNet)
- [ ] Load the official `torchvision` VGG-16 weights into *your* model by mapping the state dict,
      and check you get identical outputs. Strong proof that your architecture is exact.
- [ ] Write your own `Conv2d` with `torch.nn.functional.unfold` + matmul and check it against `nn.Conv2d`
- [ ] Visualise first-layer filters and feature maps; implement Grad-CAM
- [ ] Mixed precision training (`torch.autocast`) and its speed-up

## Phase 10: Polish for GitHub
- [ ] README: overview, architecture table, results table, plots, how to reproduce
- [ ] GitHub Actions workflow running `pytest` on CPU
- [ ] Type hints, docstrings, consistent formatting (`ruff format`)
- [ ] Short write-up of what you learned (`docs/notes.md`, or a blog post linked from the README)
