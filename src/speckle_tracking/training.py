"""Training an SNN on windows of frames and displacement labels.

The loss is the mean squared error of the displacement in mm, left out for the
first time steps of each window: every window starts with all neurons at rest, so
the network has seen too few events there to know where the plate is. Padding
after the end of a shorter recording is left out as well.

Public API
----------
scored_steps — which time steps count in the loss and the metrics.
displacement_loss — the mean squared displacement error after the warm-up.
EpochResult — the mean loss and the gradient norm of each update of one epoch.
train_epoch — one pass over the training windows that updates the model.
predict — the model's output for some windows, without updating the model.
"""

import math
from collections.abc import Iterable
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional


def scored_steps(is_real_step: torch.Tensor, warmup_steps: int) -> torch.Tensor:
    """Return True at each real time step after the warm-up of each window.

    Parameters
    ----------
    is_real_step — True at each real time step and False at padding, with shape
        (windows, time steps), such as WindowDataset.is_real_step.
    warmup_steps — the number of time steps at the start of each window that are
        left out.
    """
    steps = torch.arange(is_real_step.shape[1])
    return is_real_step & (steps >= warmup_steps)


def displacement_loss(
    predicted: torch.Tensor,
    target: torch.Tensor,
    warmup_steps: int,
    is_real_step: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return the mean squared error in mm² over the real steps after the warm-up.

    Parameters
    ----------
    predicted — the model's displacement in mm, with shape (batch, time steps).
    target — the label's displacement in mm, of the same shape.
    warmup_steps — the number of time steps at the start of each window that are
        left out.
    is_real_step — True at each real time step and False at padding, of the same
        shape; None when no window is padded.
    """
    if is_real_step is None:
        is_real_step = torch.ones_like(target, dtype=torch.bool)
    scored = scored_steps(is_real_step, warmup_steps)
    return functional.mse_loss(predicted[scored], target[scored])


@dataclass(frozen=True)
class EpochResult:
    """The outcome of one pass over the training windows.

    Attributes
    ----------
    mean_loss — the loss in mm² averaged over the windows.
    gradient_norms — the norm of the gradient of all parameters at each update, in
        the order of the updates, measured before any clipping.
    """

    mean_loss: float
    gradient_norms: list[float]


def train_epoch(
    model: nn.Module,
    batches: Iterable[tuple[torch.Tensor, torch.Tensor]],
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
    max_gradient_norm: float = 0.0,
) -> EpochResult:
    """Update the model on every batch once and return the loss and gradient norms.

    Parameters
    ----------
    model — the SNN, taking frames and returning the displacement per time step.
    batches — pairs of frames and displacement labels, such as a DataLoader.
    optimizer — the optimizer of the model's parameters.
    warmup_steps — the time steps at the start of each window left out of the loss.
    max_gradient_norm — the largest gradient norm an update may use: a larger
        gradient is scaled down to this norm before the update; 0 for no limit.
    """
    norm_limit = max_gradient_norm if max_gradient_norm > 0 else math.inf
    model.train()
    loss_sum = 0.0
    windows = 0
    gradient_norms = []
    for frames, target in batches:
        optimizer.zero_grad()
        loss = displacement_loss(model(frames), target, warmup_steps)
        loss.backward()
        # Returns the norm before clipping; with no limit, it only measures the norm.
        gradient_norm = nn.utils.clip_grad_norm_(model.parameters(), norm_limit)
        optimizer.step()

        loss_sum += loss.item() * len(frames)
        windows += len(frames)
        gradient_norms.append(gradient_norm.item())

    return EpochResult(loss_sum / windows, gradient_norms)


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
