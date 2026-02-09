# Pix2Pix Training Workflow

> Train a pix2pix conditional GAN for paired image-to-image translation using PyTorch.

## Overview

### What is this?

This repository implements the complete training workflow for **pix2pix**, a conditional generative adversarial network (cGAN) that learns to translate images from one domain to another using paired training examples. Given an input image (e.g., a sketch, a segmentation map, or a daytime photo), the trained model generates a corresponding output image (e.g., a photo, a building facade, or a nighttime scene).

### Why use this?

Paired image translation is a common need across computer vision applications. Without pix2pix, you would need to manually design feature extractors and transformation rules for each domain pair. Pix2pix learns these mappings automatically from example pairs, producing realistic outputs with a single general-purpose architecture. The training combines adversarial loss (to produce visually realistic outputs) with L1 reconstruction loss (to stay faithful to the ground truth).

### When to use this?

Use this workflow when you have a dataset of **spatially aligned image pairs** where each input image has a corresponding ground-truth output. The images must be aligned at the pixel level.

**Example use cases:**
- Semantic labels to photographs (e.g., Cityscapes segmentation maps to street photos)
- Architectural labels to building facades
- Edges or sketches to photorealistic objects (e.g., edges2shoes, edges2handbags)
- Map tiles to satellite imagery (or vice versa)
- Day to night conversion
- Image colorization (grayscale to color)

---

## Quick Start

### Prerequisites

- Python 3.10+
- CUDA-capable GPU (recommended for practical training speeds)
- ~2 GB disk space for a standard dataset (e.g., facades)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-junyanz-pytorch-cyclegan-and-pix2pix-pix2pix-training.git
cd workflow-junyanz-pytorch-cyclegan-and-pix2pix-pix2pix-training
pip install -r requirements.txt
```

Or using conda:

```bash
conda env create -f environment.yml
conda activate pix2pix-training
```

### Basic Usage

```bash
# 1. Download a dataset (e.g., facades)
bash datasets/download_pix2pix_dataset.sh facades

# 2. Train the model
python scripts/train.py --dataroot ./datasets/facades --name facades_pix2pix --model pix2pix --direction BtoA

# 3. Test the trained model
python scripts/test.py --dataroot ./datasets/facades --name facades_pix2pix --model pix2pix --direction BtoA
```

---

## Project Structure

```
workflow-junyanz-pytorch-cyclegan-and-pix2pix-pix2pix-training/
├── README.md
├── requirements.txt
├── environment.yml
├── .gitignore
├── config/
│   └── default.yaml              # Default hyperparameters reference
├── src/
│   ├── __init__.py
│   ├── models/
│   │   ├── __init__.py           # Model factory (dynamic import)
│   │   ├── base_model.py         # Abstract base class for all models
│   │   ├── networks.py           # Generator, discriminator, and loss definitions
│   │   └── pix2pix_model.py      # Pix2pix model (G + conditional D + losses)
│   ├── data/
│   │   ├── __init__.py           # Dataset factory and DataLoader wrapper
│   │   ├── base_dataset.py       # Abstract base class and transform utilities
│   │   ├── aligned_dataset.py    # Paired image dataset (A|B side-by-side)
│   │   └── image_folder.py       # Image file discovery utilities
│   ├── training/
│   │   ├── __init__.py
│   │   ├── options.py            # Command-line option parsing (train + test)
│   │   └── visualizer.py         # Loss logging, HTML galleries, wandb integration
│   └── utils/
│       ├── __init__.py
│       ├── helpers.py            # Tensor-to-image, DDP setup, file I/O
│       └── html_gallery.py       # HTML page generation with dominate
├── scripts/
│   ├── train.py                  # Main training entry point
│   └── test.py                   # Evaluation / inference entry point
└── datasets/
    ├── download_pix2pix_dataset.sh  # Download standard pix2pix datasets
    └── combine_A_and_B.py           # Create paired images from separate directories
```

**Why this structure?** This is an ML training workflow, so the code is organized by responsibility: `models/` for network architectures and training logic, `data/` for dataset loading and preprocessing, `training/` for the training loop orchestration (options, visualization), and `utils/` for shared helpers. Entry points in `scripts/` keep the top level clean. Configuration defaults live in `config/` for reference, while actual configuration is done via command-line arguments.

---

## Configuration

All configuration is done through command-line arguments to `scripts/train.py`. The file `config/default.yaml` documents the default values for reference.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--dataroot` | Path to dataset directory (required) | — |
| `--name` | Experiment name (determines checkpoint directory) | `experiment_name` |
| `--model` | Model type | `pix2pix` |
| `--direction` | Translation direction: `AtoB` or `BtoA` | `AtoB` |
| `--netG` | Generator architecture | `unet_256` |
| `--netD` | Discriminator architecture | `basic` (70x70 PatchGAN) |
| `--norm` | Normalization type | `batch` |
| `--gan_mode` | GAN loss type: `vanilla`, `lsgan`, `wgangp` | `vanilla` |
| `--lambda_L1` | Weight for L1 reconstruction loss | `100.0` |
| `--lr` | Learning rate for Adam optimizer | `0.0002` |
| `--beta1` | Adam momentum parameter | `0.5` |
| `--n_epochs` | Epochs at initial learning rate | `100` |
| `--n_epochs_decay` | Epochs to linearly decay LR to zero | `100` |
| `--batch_size` | Training batch size | `1` |
| `--load_size` | Scale images to this size before cropping | `286` |
| `--crop_size` | Crop images to this size | `256` |

---

## Detailed Usage

### Step-by-Step Guide

#### Step 1: Environment Setup

Install dependencies using pip or conda (see Quick Start above).

#### Step 2: Dataset Preparation

**Option A: Download a standard dataset**

```bash
# Available: night2day, edges2handbags, edges2shoes, facades, maps
bash datasets/download_pix2pix_dataset.sh facades
```

The dataset will be extracted to `./datasets/facades/` with `train/` and `test/` subdirectories containing side-by-side A|B paired images.

**Option B: Use your own paired images**

If you have separate directories of corresponding images (A and B), combine them:

```bash
python datasets/combine_A_and_B.py \
    --fold_A /path/to/domain_A \
    --fold_B /path/to/domain_B \
    --fold_AB ./datasets/my_dataset
```

Each directory should have subdirectories like `train/` and `test/` with matching filenames.

#### Step 3: Train the Model

```bash
python scripts/train.py \
    --dataroot ./datasets/facades \
    --name facades_pix2pix \
    --model pix2pix \
    --direction BtoA \
    --n_epochs 100 \
    --n_epochs_decay 100
```

The `--direction BtoA` flag means domain B (labels) is the input and domain A (photos) is the output. Use `AtoB` if the left half of your paired images is the input.

**What happens during training:**
1. Each iteration: Generator produces fake_B = G(real_A)
2. Discriminator evaluates real pair (A, B) and fake pair (A, G(A))
3. Generator is updated with adversarial loss + L1 reconstruction loss
4. Checkpoints are saved periodically to `./checkpoints/<name>/`

#### Step 4: Monitor Training

Training losses are printed to the console and saved to `./checkpoints/<name>/loss_log.txt`. HTML galleries of intermediate results are saved at `./checkpoints/<name>/web/index.html`.

Key losses to monitor:
- **G_GAN**: Generator adversarial loss (should remain stable)
- **G_L1**: L1 reconstruction loss (should decrease steadily)
- **D_real / D_fake**: Discriminator losses (should remain balanced)

For Weights & Biases logging, add `--use_wandb`:

```bash
python scripts/train.py --dataroot ./datasets/facades --name facades_pix2pix --model pix2pix --direction BtoA --use_wandb
```

#### Step 5: Test and Evaluate

```bash
python scripts/test.py \
    --dataroot ./datasets/facades \
    --name facades_pix2pix \
    --model pix2pix \
    --direction BtoA \
    --eval
```

Results (input, generated output, ground truth) are saved as an HTML gallery at `./results/<name>/test_latest/index.html`.

### Advanced Options

**Distributed training (multi-GPU):**

```bash
torchrun --nproc_per_node=2 scripts/train.py \
    --dataroot ./datasets/facades \
    --name facades_pix2pix \
    --model pix2pix \
    --direction BtoA
```

**Resume training from a checkpoint:**

```bash
python scripts/train.py \
    --dataroot ./datasets/facades \
    --name facades_pix2pix \
    --model pix2pix \
    --direction BtoA \
    --continue_train \
    --epoch_count 101
```

**Custom generator/discriminator:**

```bash
# Use ResNet generator instead of U-Net
python scripts/train.py --dataroot ./datasets/facades --name facades_resnet --model pix2pix --netG resnet_9blocks --norm instance --direction BtoA

# Use LSGAN loss instead of vanilla BCE
python scripts/train.py --dataroot ./datasets/facades --name facades_lsgan --model pix2pix --gan_mode lsgan --direction BtoA
```

---

## References

- [pix2pix Paper (Isola et al., 2017)](https://arxiv.org/abs/1611.07004) — "Image-to-Image Translation with Conditional Adversarial Networks"
- [Original PyTorch Implementation](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix) by Jun-Yan Zhu et al.
- [Training Tips](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix/blob/master/docs/tips.md)

---

## License

This project is based on the [pytorch-CycleGAN-and-pix2pix](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix) repository, which is released under the BSD License.
