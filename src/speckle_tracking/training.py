"""Training an SNN on windows of frames and displacement labels.

The loss is the mean squared error of the displacement in mm, left out for the
first time steps of each window: every window starts with all neurons at rest, so
the network has seen too few events there to know where the plate is.

Public API
----------
displacement_loss — the mean squared displacement error after the warm-up.
train_epoch — one pass over the training windows that updates the model.
predict — the model's output for some windows, without updating the model.
"""

from collections.abc import Iterable

import torch
from torch import nn
from torch.nn import functional


def displacement_loss(
    predicted: torch.Tensor, target: torch.Tensor, warmup_steps: int
) -> torch.Tensor:
    """Return the mean squared error in mm² over the steps after the warm-up.

    Parameters
    ----------
    predicted — the model's displacement in mm, with shape (batch, time steps).
    target — the label's displacement in mm, of the same shape.
    warmup_steps — the number of time steps at the start of each window that are
        left out.
    """
    return functional.mse_loss(predicted[:, warmup_steps:], target[:, warmup_steps:])


def train_epoch(
    model: nn.Module,
    batches: Iterable[tuple[torch.Tensor, torch.Tensor]],
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
) -> float:
    """Update the model on every batch once and return the mean loss per window.

    Parameters
    ----------
    model — the SNN, taking frames and returning the displacement per time step.
    batches — pairs of frames and displacement labels, such as a DataLoader.
    optimizer — the optimizer of the model's parameters.
    warmup_steps — the time steps at the start of each window left out of the loss.
    """
    model.train()
    loss_sum = 0.0
    windows = 0
    for frames, target in batches:
        optimizer.zero_grad()
        loss = displacement_loss(model(frames), target, warmup_steps)
        loss.backward()
        optimizer.step()

        loss_sum += loss.item() * len(frames)
        windows += len(frames)

    return loss_sum / windows


@torch.no_grad()
def predict(model: nn.Module, frames: torch.Tensor, batch_size: int) -> torch.Tensor:
    """Return the model's displacement in mm for every window, without updating it.

    Parameters
    ----------
    model — the SNN, taking frames and returning the displacement per time step.
    frames — the frames of every window, such as WindowDataset.frames.
    batch_size — the number of windows the model is run on at a time.

    Returns
    -------
    The displacement, with shape (windows, time steps).
    """
    model.eval()
    return torch.cat([model(batch) for batch in frames.split(batch_size)])
