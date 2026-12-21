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
| 02 | VGG16-BN | Deep CNN / Transfer Learning | Done: frozen baseline, augmentation, last-conv fine-tuning |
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
| v0.2.1 | [`02_vgg16/v0.2.1_augmentation`](notebooks/02_vgg16/v0.2.1_augmentation.ipynb) | VGG16-BN + data augmentation | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Donziglary/Food-for-Weights/blob/main/notebooks/02_vgg16/v0.2.1_augmentation.ipynb) |
| v0.2.3 | [`02_vgg16/v0.2.3_finetune`](notebooks/02_vgg16/v0.2.3_finetune.ipynb) | VGG16-BN + augmentation, last convolution fine-tuned | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Donziglary/Food-for-Weights/blob/main/notebooks/02_vgg16/v0.2.3_finetune.ipynb) |

Version v0.2.2 was not released.

## Results

> Development-subset results: models are trained on 30% of the official
> train split. They are not comparable with full-data runs. Single seed (42).

| Model | Version | Init | Params (trainable / total) | Test Top-1 | Test Top-5 | Test Macro F1 |
|---|---|---|---|---|---|---|
| TinyVGG | v0.1.0 | Scratch | 1.20M / 1.20M | 34.06% | 62.92% | 0.3356 |
| VGG16-BN | v0.2.0 | ImageNet (frozen backbone) | 0.41M / 134.68M | 57.75% | 83.31% | 0.5701 |
| VGG16-BN + augmentation | v0.2.1 | ImageNet (frozen backbone) | 0.41M / 134.68M | 57.61% | 83.43% | 0.5718 |
| VGG16-BN + augmentation + fine-tuning | v0.2.3 | ImageNet (last conv + head trained) | 2.77M / 134.68M | 69.86% | 90.78% | 0.6955 |

Full metrics are in [`results/model_comparison.csv`](results/model_comparison.csv).

### Training curves (VGG16-BN)

| v0.2.0 baseline | v0.2.1 augmentation | v0.2.3 fine-tuning |
|---|---|---|
| ![VGG16-BN baseline curves](assets/figures/vgg16_bn_baseline_curves.png) | ![VGG16-BN augmentation curves](assets/figures/vgg16_bn_augmentation_curves.png) | ![VGG16-BN fine-tuning curves](assets/figures/vgg16_bn_augmentation_finetune_curves.png) |

**Findings so far**

- VGG16-BN with a frozen ImageNet backbone improves test Top-1 accuracy by
  23.69 percentage points over the scratch-trained TinyVGG, while training
  fewer parameters (0.41M vs 1.20M). The two models differ in both architecture
  and initialization, so the gain cannot be attributed to depth or width alone.
- Data augmentation with a frozen backbone (v0.2.1) produced no measurable change
  in accuracy: test Top-1 was 57.61% against 57.75%, well within the sampling noise.
  It stopped the validation loss from rising, but both runs plateau at about
  53-54% validation accuracy.
- Fine-tuning the last convolutional layer (v0.2.3) raised test Top-1 accuracy
  by 12.25 percentage points over v0.2.1 (69.86% vs 57.61%) and Top-5 to 90.78%,
  far beyond the sampling noise. This supports the hypothesis that the frozen
  features were the bottleneck. The best epoch was the last one (20), so training
  ended at the epoch cap and the potential of VGG16-BN was not exhausted.
- No fine-tuned run without augmentation exists, so the contribution of
  augmentation in the fine-tuned setting is not isolated.

## Experimental Protocol

- **Data:** Food-101 development subset with 22,725 training images (30% of the
  official train split) and 7,575 stratified validation images (10%).
  The official test set (25,250 images) is evaluated once per run, after training.
- **Split:** fixed by seed 42 in [`src/data.py`](src/data.py); indices are saved in
  [`results/split_indices.npz`](results/split_indices.npz).
- **Preprocessing:** resize to 256, center crop to 224, ImageNet normalization.
  Validation and test images always use this deterministic pipeline.
  Augmentation is applied to training images only, and only when it is the
  experimental variable.
- **Augmentation recipe (v0.2.1, v0.2.3):** RandomResizedCrop (scale 0.75-1.0,
  ratio 0.85-1.15), horizontal flip (p=0.5), TrivialAugmentWide,
  RandomErasing (p=0.15).
- **Training:** AdamW (learning rate 1e-3, weight decay 1e-4), batch size 64,
  up to 20 epochs, mixed precision (fp16). The best checkpoint is selected on
  validation accuracy.
- **Early stopping:** on validation Top-1. Runs up to v0.2.1 used patience 5 with
  any improvement counted. From v0.2.3 only gains above 0.5 percentage points
  count, with patience 4.
- **Fine-tuning (v0.2.3):** the last convolution (conv5_3) and its BatchNorm affine
  parameters are trained with a learning rate of 1e-4. BatchNorm running statistics
  stay frozen, and the new head keeps 1e-3.
- **Metrics:** Top-1, Top-5, macro F1, parameters (trainable / total),
  training time, peak GPU memory (not comparable across sessions).
- **Reading the results:** every run uses a single seed. Differences below about
  1 percentage point (sampling noise is roughly +/-1.1 on validation and +/-0.6
  on test at 95% confidence) are not treated as improvements.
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