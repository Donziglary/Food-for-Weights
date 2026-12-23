"""Training and evaluation steps shared by the Food-101 experiments."""

from collections.abc import Iterable

import torch
from torch import nn
from torchvision.ops import StochasticDepth
from tqdm.auto import tqdm

# Layers whose train mode would change the behavior of a frozen backbone.
_MODE_SENSITIVE_LAYERS = (nn.BatchNorm1d, nn.BatchNorm2d, StochasticDepth)


def _to_device(
    images: torch.Tensor, labels: torch.Tensor, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Moves one batch to the device, with images in channels-last format."""
    images = images.to(
        device, memory_format=torch.channels_last, non_blocking=True
    )
    return images, labels.to(device, non_blocking=True)


def train_step(
    model: nn.Module,
    dataloader: Iterable,
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    frozen_backbone: bool = True,
) -> tuple[float, float]:
    """Trains the model for one epoch.

    Args:
        model: Model to train.
        dataloader: Batches of `(images, labels)`.
        loss_fn: Loss that returns the mean over a batch.
        optimizer: Optimizer of the trainable parameters.
        scaler: Gradient scaler for mixed precision.
        device: Device of the model.
        frozen_backbone: If True, BatchNorm and StochasticDepth layers stay in
            evaluation mode. Pass False when training from scratch.

    Returns:
        A tuple `(loss, accuracy)` averaged over all samples.
    """
    model.train()
    if frozen_backbone:
        for module in model.modules():
            if isinstance(module, _MODE_SENSITIVE_LAYERS):
                module.eval()

    total_loss = torch.zeros((), device=device)
    total_correct = torch.zeros((), dtype=torch.long, device=device)
    total_samples = 0

    for images, labels in tqdm(dataloader, leave=False):
        images, labels = _to_device(images, labels, device)

        # Forward pass
        with torch.autocast(
            device.type, dtype=torch.float16, enabled=device.type == "cuda"
        ):
            logits = model(images)
            loss = loss_fn(logits, labels)

        # Backward pass
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        # Metrics stay on the device to avoid a sync on every batch
        batch_size = labels.size(0)
        total_loss += loss.detach() * batch_size
        total_correct += (logits.argmax(dim=1) == labels).sum()
        total_samples += batch_size

    return (
        total_loss.item() / total_samples,
        total_correct.item() / total_samples,
    )


def eval_step(
    model: nn.Module,
    dataloader: Iterable,
    loss_fn: nn.Module,
    device: torch.device,
) -> dict:
    """Evaluates the model on every batch of the dataloader.

    Args:
        model: Model to evaluate.
        dataloader: Batches of `(images, labels)`.
        loss_fn: Loss that returns the mean over a batch.
        device: Device of the model.

    Returns:
        A dict with `loss`, `top1_accuracy`, `top5_accuracy`, and the CPU
        tensors `predictions` and `labels`.
    """
    model.eval()

    total_loss = torch.zeros((), device=device)
    top1_correct = torch.zeros((), dtype=torch.long, device=device)
    top5_correct = torch.zeros((), dtype=torch.long, device=device)
    total_samples = 0
    all_predictions = []
    all_labels = []

    with torch.inference_mode():
        for images, labels in tqdm(dataloader, leave=False):
            images, labels = _to_device(images, labels, device)

            # Forward pass
            with torch.autocast(
                device.type, dtype=torch.float16, enabled=device.type == "cuda"
            ):
                logits = model(images)
            logits = logits.float()

            # Metrics
            batch_size = labels.size(0)
            top5_hits = logits.topk(5, dim=1).indices == labels.unsqueeze(1)
            total_loss += loss_fn(logits, labels) * batch_size
            top1_correct += top5_hits[:, 0].sum()
            top5_correct += top5_hits.any(dim=1).sum()
            total_samples += batch_size
            all_predictions.append(logits.argmax(dim=1))
            all_labels.append(labels)

    return {
        "loss": total_loss.item() / total_samples,
        "top1_accuracy": top1_correct.item() / total_samples,
        "top5_accuracy": top5_correct.item() / total_samples,
        "predictions": torch.cat(all_predictions).cpu(),
        "labels": torch.cat(all_labels).cpu(),
    }