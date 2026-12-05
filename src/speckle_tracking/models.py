"""Spiking neural networks that estimate the plate's displacement at each time step.

Public API
----------
ConvSNN — a compact convolutional SNN with a non-spiking output neuron.
"""

import snntorch as snn
import torch
from torch import nn
from torch.nn import functional

# The two max-pooling layers each halve the rows and the columns.
_POOLING = 2


class ConvSNN(nn.Module):
    """A compact convolutional SNN whose output membrane potential is the displacement.

    Each time step's frame passes through two convolution layers, each followed by
    max pooling and a layer of leaky integrate-and-fire (LIF) neurons, then
    through a linear layer into one output neuron. The output neuron is never reset,
    so its membrane potential is a continuous value, read as the displacement at
    every time step. Every layer's membrane decay rate beta is learned.
    """

    def __init__(self, input_shape: tuple[int, int, int], beta: float = 0.9) -> None:
        """Build the layers.

        Parameters
        ----------
        input_shape — the channels, rows and columns of one frame, such as
            WindowDataset.frame_shape.
        beta — the starting membrane decay rate per time step of every layer.
        """
        super().__init__()
        channels, rows, columns = input_shape
        pooled_rows = rows // _POOLING // _POOLING
        pooled_columns = columns // _POOLING // _POOLING

        self.conv1 = nn.Conv2d(channels, 8, kernel_size=3, padding=1)
        self.lif1 = snn.Leaky(beta=beta, learn_beta=True)
        self.conv2 = nn.Conv2d(8, 16, kernel_size=3, padding=1)
        self.lif2 = snn.Leaky(beta=beta, learn_beta=True)
        self.readout = nn.Linear(16 * pooled_rows * pooled_columns, 1)
        self.output_neuron = snn.Leaky(
            beta=beta, learn_beta=True, reset_mechanism="none"
        )

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        """Return the displacement at every time step of a batch of windows.

        Every neuron starts each window at a membrane potential of 0.

        Parameters
        ----------
        frames — event counts with shape (batch, time steps, channels, rows,
            columns).

        Returns
        -------
        The output neuron's membrane potential, with shape (batch, time steps).
        """
        batch, steps, _, rows, columns = frames.shape
        mem1 = frames.new_zeros(batch, 8, rows // _POOLING, columns // _POOLING)
        pooled_rows = rows // _POOLING // _POOLING
        pooled_columns = columns // _POOLING // _POOLING
        mem2 = frames.new_zeros(batch, 16, pooled_rows, pooled_columns)
        mem_output = frames.new_zeros(batch, 1)

        outputs = []
        for step in range(steps):
            current1 = functional.max_pool2d(self.conv1(frames[:, step]), _POOLING)
            spikes1, mem1 = self.lif1(current1, mem1)
            current2 = functional.max_pool2d(self.conv2(spikes1), _POOLING)
            spikes2, mem2 = self.lif2(current2, mem2)
            current_output = self.readout(spikes2.flatten(start_dim=1))
            _, mem_output = self.output_neuron(current_output, mem_output)
            outputs.append(mem_output)

        return torch.stack(outputs, dim=1).reshape(batch, steps)
