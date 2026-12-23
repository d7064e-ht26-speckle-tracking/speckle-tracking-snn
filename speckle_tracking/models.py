"""Spiking neural networks that estimate the plate's displacement at each time step.

A run file's [model] section names one of these classes and gives a value for each
of its other arguments. The arguments have no default values, so a setting left out
of the run file stops the run instead of being used without being logged.

Public API
----------
ConvSNN — a compact convolutional SNN with a non-spiking output neuron.
build_model — the untrained model that a run file's [model] section describes.
"""

from collections.abc import Sequence
from typing import Any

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
    every time step. Every layer's membrane decay rate beta is learned. If the
    model is recurrent, the second LIF layer also receives its own spikes from the
    step before, through a 3 x 3 convolution.
    """

    def __init__(
        self,
        input_shape: tuple[int, int, int],
        beta: float,
        output_beta: float,
        conv_channels: Sequence[int],
        recurrent: bool,
        recurrent_weight_scale: float = 1.0,
    ) -> None:
        """Build the layers.

        Parameters
        ----------
        input_shape — the channels, rows and columns of one frame, such as
            WindowDataset.frame_shape.
        beta — the starting membrane decay rate per time step of the two LIF
            layers.
        output_beta — the starting membrane decay rate per time step of the output
            neuron, which sets how long the output remembers earlier steps.
        conv_channels — the number of output channels of each of the two
            convolution layers.
        recurrent — whether the second LIF layer receives its own spikes from the
            step before.
        recurrent_weight_scale — the factor that the recurrent convolution's
            starting weights and bias are multiplied by; 1 keeps PyTorch's
            default. Not used if the model isn't recurrent.
        """
        super().__init__()
        self._channels1, self._channels2 = conv_channels
        self._recurrent = recurrent
        channels, rows, columns = input_shape
        pooled_rows = rows // _POOLING // _POOLING
        pooled_columns = columns // _POOLING // _POOLING

        self.conv1 = nn.Conv2d(channels, self._channels1, kernel_size=3, padding=1)
        self.lif1 = snn.Leaky(beta=beta, learn_beta=True)
        self.conv2 = nn.Conv2d(
            self._channels1, self._channels2, kernel_size=3, padding=1
        )
        if recurrent:
            self.lif2: snn.LIF = snn.RLeaky(
                beta=beta,
                learn_beta=True,
                conv2d_channels=self._channels2,
                kernel_size=3,
            )
            recurrent_convolution = self.lif2.recurrent
            assert isinstance(recurrent_convolution, nn.Module)
            # The gradient passes once through this convolution per step back in time,
            # so default weights let it explode over a whole recording.
            with torch.no_grad():
                for parameter in recurrent_convolution.parameters():
                    parameter.mul_(recurrent_weight_scale)
        else:
            self.lif2 = snn.Leaky(beta=beta, learn_beta=True)
        self.readout = nn.Linear(self._channels2 * pooled_rows * pooled_columns, 1)
        self.output_neuron = snn.Leaky(
            beta=output_beta, learn_beta=True, reset_mechanism="none"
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
        mem1 = frames.new_zeros(
            batch, self._channels1, rows // _POOLING, columns // _POOLING
        )
        pooled_rows = rows // _POOLING // _POOLING
        pooled_columns = columns // _POOLING // _POOLING
        mem2 = frames.new_zeros(batch, self._channels2, pooled_rows, pooled_columns)
        spikes2 = frames.new_zeros(batch, self._channels2, pooled_rows, pooled_columns)
        mem_output = frames.new_zeros(batch, 1)

        outputs = []
        for step in range(steps):
            current1 = functional.max_pool2d(self.conv1(frames[:, step]), _POOLING)
            spikes1, mem1 = self.lif1(current1, mem1)
            current2 = functional.max_pool2d(self.conv2(spikes1), _POOLING)
            if self._recurrent:
                spikes2, mem2 = self.lif2(current2, spikes2, mem2)
            else:
                spikes2, mem2 = self.lif2(current2, mem2)
            current_output = self.readout(spikes2.flatten(start_dim=1))
            _, mem_output = self.output_neuron(current_output, mem_output)
            outputs.append(mem_output)

        return torch.stack(outputs, dim=1).reshape(batch, steps)


# The classes that the name in a run file's [model] section can choose between.
_MODEL_CLASSES: dict[str, type[nn.Module]] = {"ConvSNN": ConvSNN}


def build_model(
    settings: dict[str, Any], input_shape: tuple[int, int, int]
) -> nn.Module:
    """Return the untrained model that a run file's [model] section describes.

    Raises ValueError if no model class has the given name, and TypeError if a
    setting is missing or isn't an argument of the class.

    Parameters
    ----------
    settings — the [model] section: the name of the model class, and a value for
        each of its arguments except input_shape.
    input_shape — the channels, rows and columns of one frame, such as
        WindowDataset.frame_shape.
    """
    name = settings["name"]
    if name not in _MODEL_CLASSES:
        raise ValueError(f"Unknown model {name!r}; known are {list(_MODEL_CLASSES)}")

    arguments = {key: value for key, value in settings.items() if key != "name"}
    return _MODEL_CLASSES[name](input_shape, **arguments)
