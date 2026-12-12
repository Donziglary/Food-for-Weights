"""Data splitting and DataLoader helpers for the Food-101 experiments.

Every experiment imports the constants and functions below, so all models
are trained and validated on exactly the same samples.
"""

import os
from collections.abc import Sequence

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, Subset

SEED = 42
TRAIN_FRACTION = 0.30  # Development subset of the official train split.
VAL_FRACTION = 0.10
NUM_WORKERS = os.cpu_count() or 0
PREFETCH_FACTOR = 4


def split_indices(
    labels: Sequence[int],
    train_fraction: float = TRAIN_FRACTION,
    val_fraction: float = VAL_FRACTION,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Creates stratified train and validation indices.

    The validation indices depend on `train_fraction`, so both fractions and
    the seed must stay fixed across all experiments.

    Args:
        labels: Class label of every sample.
        train_fraction: Fraction of all samples used for training.
        val_fraction: Fraction of all samples used for validation.
        seed: Random seed of the split.

    Returns:
        A tuple `(train_indices, val_indices)` of integer arrays.
    """
    train_indices, val_indices = train_test_split(
        np.arange(len(labels)),
        train_size=train_fraction,
        test_size=val_fraction,
        stratify=labels,
        random_state=seed,
    )
    return train_indices, val_indices


def _create_loader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    persistent_workers: bool,
    generator: torch.Generator | None = None,
) -> DataLoader:
    """Creates a DataLoader with the settings shared by all loaders."""
    use_workers = num_workers > 0
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=persistent_workers and use_workers,
        prefetch_factor=PREFETCH_FACTOR if use_workers else None,
        generator=generator,
    )


def get_train_val_loaders(
    train_dataset: Dataset,
    batch_size: int,
    val_dataset: Dataset | None = None,
    train_fraction: float = TRAIN_FRACTION,
    val_fraction: float = VAL_FRACTION,
    seed: int = SEED,
    num_workers: int = NUM_WORKERS,
) -> tuple[DataLoader, DataLoader]:
    """Creates seeded train and validation DataLoaders from one dataset.

    Both loaders use the same stratified split. Pass `val_dataset` when the
    training data uses augmentation, so validation keeps its own transform.
    The validation loader uses twice the training batch size because no
    gradients are stored during evaluation.

    Args:
        train_dataset: Food-101 train split with the training transform.
        batch_size: Training batch size.
        val_dataset: Same samples as `train_dataset` with the evaluation
            transform. Defaults to `train_dataset`.
        train_fraction: Fraction of all samples used for training.
        val_fraction: Fraction of all samples used for validation.
        seed: Seed for the split and the training shuffle order.
        num_workers: Number of DataLoader worker processes.

    Returns:
        A tuple `(train_loader, val_loader)`. The split indices are available
        as `loader.dataset.indices`.

    Raises:
        ValueError: If the two datasets have different lengths.
    """
    val_dataset = val_dataset if val_dataset is not None else train_dataset
    if len(train_dataset) != len(val_dataset):
        raise ValueError("train_dataset and val_dataset must have equal length.")

    # Food101 only exposes its labels through this attribute.
    labels = np.asarray(train_dataset._labels)  # pylint: disable=protected-access
    train_indices, val_indices = split_indices(
        labels, train_fraction, val_fraction, seed
    )

    train_loader = _create_loader(
        Subset(train_dataset, train_indices),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        persistent_workers=True,
        generator=torch.Generator().manual_seed(seed),
    )
    val_loader = _create_loader(
        Subset(val_dataset, val_indices),
        batch_size=2 * batch_size,
        shuffle=False,
        num_workers=num_workers,
        persistent_workers=True,
    )
    return train_loader, val_loader


def get_test_loader(
    test_dataset: Dataset,
    batch_size: int,
    num_workers: int = NUM_WORKERS,
) -> DataLoader:
    """Creates the test DataLoader. Use it only for the final evaluation.

    Args:
        test_dataset: Food-101 test split with the evaluation transform.
        batch_size: Training batch size; the test loader uses twice this.
        num_workers: Number of DataLoader worker processes.

    Returns:
        A non-shuffled DataLoader over the whole test split.
    """
    return _create_loader(
        test_dataset,
        batch_size=2 * batch_size,
        shuffle=False,
        num_workers=num_workers,
        persistent_workers=False,
    )
