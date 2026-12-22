# Food for Weights

### 101 Dishes. 10 Models. An Unhealthy Obsession with Accuracy.

An experimental journey through 10 deep learning architectures
on the Food-101 dataset, built with PyTorch.

## Project Overview

This project compares image classification architectures on Food-101, from a
CNN built from scratch to modern CNNs and Vision Transformers. Every experiment
uses the same data split, seed, and evaluation protocol, and every reported
number comes from a real run.

## Experimental Roadmap

| ID | Architecture | Status |
|---|---|---|
| 01 | TinyVGG | Done |
| 02 | VGG16-BN | Done: baseline, augmentation, fine-tuning |
| 03 | AlexNet | Done |
| 04 | MobileNetV3-Large | Next |
| 05 | DenseNet121 | Planned |
| 06 | ResNet50 | Planned |
| 07 | EfficientNet-B0 | Planned |
| 08 | ViT-B/16 | Planned |
| 09 | Swin-T | Planned |
| 10 | ConvNeXt-Tiny | Planned |

**Roadmap change (after v0.3.0).** The remaining models are ordered by their
ImageNet accuracy, ResNet18 is replaced by Swin-T, and every model uses one
shared setup (frozen pretrained backbone, new linear head, same augmentation).
The earlier plan of one different technique per model is dropped, so that the
architectures can be compared under the same conditions.

## Experiment Index

| Version | Notebook | Description |
|---|---|---|
| v0.1.0 | [`01_tiny_vgg/v0.1.0_baseline`](notebooks/01_tiny_vgg/v0.1.0_baseline.ipynb) | TinyVGG trained from scratch |
| v0.2.0 | [`02_vgg16/v0.2.0_baseline`](notebooks/02_vgg16/v0.2.0_baseline.ipynb) | VGG16-BN, frozen backbone |
| v0.2.1 | [`02_vgg16/v0.2.1_augmentation`](notebooks/02_vgg16/v0.2.1_augmentation.ipynb) | VGG16-BN + augmentation |
| v0.2.3 | [`02_vgg16/v0.2.3_finetune`](notebooks/02_vgg16/v0.2.3_finetune.ipynb) | VGG16-BN, last convolution fine-tuned |
| v0.3.0 | [`03_alexnet/v0.3.0_augmentation`](notebooks/03_alexnet/v0.3.0_augmentation.ipynb) | AlexNet, frozen backbone + augmentation |

Version v0.2.2 was not released.

## Results

> Development subset (30% of the official train split), single seed (42).
> Not comparable with full-data runs.

| Model | Version | Setup | Test Top-1 | Test Top-5 | Test Macro F1 |
|---|---|---|---|---|---|
| TinyVGG | v0.1.0 | From scratch | 34.06% | 62.92% | 0.3356 |
| VGG16-BN | v0.2.0 | Frozen | 57.75% | 83.31% | 0.5701 |
| VGG16-BN | v0.2.1 | Frozen + augmentation | 57.61% | 83.43% | 0.5718 |
| VGG16-BN | v0.2.3 | Fine-tuned last conv + augmentation | 69.86% | 90.78% | 0.6955 |
| AlexNet | v0.3.0 | Frozen + augmentation | 42.06% | 69.86% | 0.4146 |

Full metrics are in [`results/model_comparison.csv`](results/model_comparison.csv).

### Training Curves

| VGG16-BN v0.2.0 | VGG16-BN v0.2.1 |
|---|---|
| ![v0.2.0](assets/figures/vgg16_bn_baseline_curves.png) | ![v0.2.1](assets/figures/vgg16_bn_augmentation_curves.png) |

| VGG16-BN v0.2.3 | AlexNet v0.3.0 |
|---|---|
| ![v0.2.3](assets/figures/vgg16_bn_augmentation_finetune_curves.png) | ![v0.3.0](assets/figures/alexnet_augmentation_curves.png) |

## Findings So Far

- Augmentation with a frozen VGG16-BN backbone produced no measurable change
  (57.61% vs 57.75% test Top-1).
- Fine-tuning the last convolution raised test Top-1 by 12.25 percentage points.
  That run stopped at the epoch cap, so it had not necessarily converged.
- With the same frozen setup, AlexNet scored 15.55 points below VGG16-BN.
- TinyVGG and the pretrained models differ in initialization, so their gap
  cannot be attributed to architecture alone.

## Experimental Protocol

- **Data:** 22,725 training and 7,575 validation images (stratified, seed 42);
  the official test set (25,250 images) is used only for the final report of
  each run. Split code: [`src/data.py`](src/data.py).
- **Preprocessing:** resize 256, center crop 224, ImageNet normalization.
- **Augmentation (training only):** RandomResizedCrop, horizontal flip,
  TrivialAugmentWide, RandomErasing.
- **Training:** AdamW (1e-3, weight decay 1e-4), batch size 64, up to 20 epochs,
  mixed precision. Best checkpoint selected on validation accuracy.
- **Early stopping:** patience 5 up to v0.2.1; from v0.2.3, patience 4 with a
  minimum gain of 0.5 percentage points.
- **From v0.3.0:** frozen backbone, no fine-tuning.
- **Tracking:** TensorBoard (from v0.2.0).

## Reproducing an Experiment

Open a notebook in Google Colab with a GPU runtime and run all cells. It clones
this repository, mounts Google Drive, and downloads Food-101. Package versions
are listed in `requirements.txt`.

## Dataset

[Food-101](https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/):
Bossard et al., ECCV 2014.

## Author

Alireza Ziglary