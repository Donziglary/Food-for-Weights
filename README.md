# Food for Weights

### 101 Dishes. 10 Models. An Unhealthy Obsession with Accuracy.

An experimental journey through 10 deep learning architectures
on the Food-101 dataset, built with PyTorch.

## Project Overview

This project follows the evolution of image classification models
through ten experimental stages. It starts with a CNN built from
scratch and moves through classic and modern architectures, up to a
Vision Transformer. Each stage asks one question: does a specific
architecture or training technique actually help?

Scientific validity comes first. Every experiment uses the same data
split, seed, and evaluation protocol, and every reported number comes
from a real run.

## Experimental Roadmap

| ID | Architecture | Main Concept | Status |
|---|---|---|---|
| 01 | TinyVGG | Custom CNN / Baseline | Baseline done |
| 02 | VGG16-BN | Deep CNN / Transfer Learning | Baseline done, augmentation planned |
| 03 | AlexNet | Classical CNN | Planned |
| 04 | ResNet18 | Residual Connections | Planned |
| 05 | ResNet50 | Deep Residual Network | Planned |
| 06 | DenseNet121 | Dense Connections | Planned |
| 07 | MobileNetV3-Large | Lightweight CNN | Planned |
| 08 | EfficientNet-B0 | Compound Scaling | Planned |
| 09 | ConvNeXt-Tiny | Modern CNN | Planned |
| 10 | ViT-B/16 | Vision Transformer | Planned |

## Experiment Index

| Version | Notebook | Description | Colab |
|---|---|---|---|
| v0.1.0 | [`01_tiny_vgg/v0.1.0_baseline`](notebooks/01_tiny_vgg/v0.1.0_baseline.ipynb) | TinyVGG trained from scratch | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Donziglary/Food-for-Weights/blob/main/notebooks/01_tiny_vgg/v0.1.0_baseline.ipynb) |
| v0.2.0 | [`02_vgg16/v0.2.0_baseline`](notebooks/02_vgg16/v0.2.0_baseline.ipynb) | VGG16-BN, frozen ImageNet backbone, new linear head | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Donziglary/Food-for-Weights/blob/main/notebooks/02_vgg16/v0.2.0_baseline.ipynb) |
| v0.2.1 | Planned | VGG16-BN with data augmentation | - |

## Results

> Development-subset results: models are trained on 30% of the official
> train split. They are not comparable with full-data runs. Single seed (42).

| Model | Version | Init | Params (trainable / total) | Test Top-1 | Test Top-5 | Test Macro F1 |
|---|---|---|---|---|---|---|
| TinyVGG | v0.1.0 | Scratch | 1.20M / 1.20M | 34.06% | 62.92% | 0.3356 |
| VGG16-BN | v0.2.0 | ImageNet (frozen backbone) | 0.41M / 134.68M | 57.75% | 83.31% | 0.5701 |

Full metrics are in [`results/model_comparison.csv`](results/model_comparison.csv).

**Findings so far**

- VGG16-BN with a frozen ImageNet backbone improves test Top-1 accuracy by
  23.69 percentage points over the scratch-trained TinyVGG, while training
  fewer parameters (0.41M vs 1.20M).
- The two models differ in both architecture and initialization, so the gain
  cannot be attributed to depth or width alone.

## Experimental Protocol

- **Data:** Food-101 development subset with 22,725 training images (30% of the
  official train split) and 7,575 stratified validation images (10%).
  The official test set (25,250 images) is evaluated once per run, after training.
- **Split:** fixed by seed 42 in [`src/data.py`](src/data.py); indices are saved in
  [`results/split_indices.npz`](results/split_indices.npz).
- **Preprocessing:** resize to 256, center crop to 224, ImageNet normalization.
  No augmentation unless it is the experimental variable.
- **Training:** AdamW (learning rate 1e-3, weight decay 1e-4), batch size 64,
  up to 20 epochs, early stopping on validation Top-1 (patience 5),
  mixed precision (fp16). The best checkpoint is selected on validation accuracy.
- **Metrics:** Top-1, Top-5, macro F1, parameters (trainable / total),
  training time, peak GPU memory.
- **Fair comparison:** pretrained and scratch-trained models are reported
  separately and their initialization is stated in every results table.
- **Tracking:** TensorBoard (from v0.2.0).

## Repository Structure

```text
Food-for-Weights/
├── notebooks/
│   ├── 01_tiny_vgg/
│   └── 02_vgg16/
├── src/
│   └── data.py          # seeded split and DataLoaders
├── results/
│   ├── model_comparison.csv
│   ├── split_indices.npz
│   └── final_report.md
├── assets/figures/
├── requirements.txt
└── README.md
```

Notebooks are named `v<version>_<technique>.ipynb` and live in one folder per model.

## Reproducing an Experiment

1. Open a notebook in Google Colab with the badge above (GPU runtime).
2. Run all cells. The notebook clones this repository, mounts Google Drive
   for checkpoints and logs, and downloads Food-101 automatically.
3. Package versions used are listed in `requirements.txt`.

## Tech Stack

- Python
- PyTorch
- Torchvision
- scikit-learn
- NumPy, Pandas, Matplotlib
- TensorBoard
- Google Colab

## Dataset

[Food-101](https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/):
101 food categories, 75,750 training images and 25,250 test images.

Bossard, L., Guillaumin, M., Van Gool, L. *Food-101 - Mining Discriminative
Components with Random Forests.* ECCV 2014.

## Author

Alireza Ziglary