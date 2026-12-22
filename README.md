# speckle-tracking-snn

A spiking neural network (SNN) that estimates the displacement of a
vibrating plate from event-camera recordings of laser speckle on the
plate's surface. Course project in D7064E Neuromorphic Computing at LTU.

A shaker vibrates a clamped metal plate, a helium-neon laser lights the
plate, and a DAVIS346 event camera records the changing speckle pattern. A
distance meter beside the shaker's rod measures the plate's vibration on an
oscilloscope, as the reference for the training labels.

<img src="figures/experimental_setup.png" alt="Experimental setup" width="400">

## Data

The recordings are too large for GitHub, so they are stored in a
[shared OneDrive folder](https://ltuse-my.sharepoint.com/:f:/g/personal/osceng-8_student_ltu_se/IgANmWQVmrXlRpa5VOpbJpqgAauqC70TAN9h2jOl5NbKEu0?e=RCEVMr),
which requires signing in with an LTU account. Download them into `data/`,
which Git ignores, keeping each recording session in its own folder:

- `data/2026-12-01_lights_on/`: six recordings taken with the room lights
  on, read by `configs/run_first_pipeline.toml`.
- `data/2026-12-04_dark/`: 20 recordings at varied amplitudes and
  frequencies, taken in the dark. The run files read 13 of them, as listed
  in `configs/split_2026-12-04_dark.toml`.

A recording's file name holds its vibration, as read from the distance
sensor's curve on the oscilloscope. The sensor gives 1 V per mm, so the
vibration amplitude in µm is half the peak-to-peak voltage in mV. The two
folders name the vibration differently:

- `2026-12-01_lights_on/`: `T_<ms>_V_<mV>`, the period in ms and the
  peak-to-peak voltage in mV, both measured by hand on the oscilloscope.
  For example, `T_48.8_V_224` vibrates with a period of 48.8 ms and an
  amplitude of 112 µm. `T_0_V_0` is the plate standing still.
- `2026-12-04_dark/`: `A_<mV>_F_<Hz>`, the peak-to-peak voltage in mV and the
  frequency in Hz, read from software on a laptop connected to the
  oscilloscope. The software labels the peak-to-peak voltage "amplitude".
  For example, `A_1678_F_4.027` vibrates at 4.027 Hz with an amplitude of
  839 µm.

## Setup

Install [uv](https://docs.astral.sh/uv/), then run `uv sync` in the repo
root. It creates the Python environment in `.venv/` with the versions
pinned in `uv.lock`.

Training can also log each run's settings and results to
[Weights & Biases](https://wandb.ai) (wandb), a website for comparing runs.
This is optional: to use it, create an account there, log in once with
`uv run wandb login`, and add `--wandb` to the training command.

## Code

[docs/pipeline.md](docs/pipeline.md) shows how the files in
`src/speckle_tracking/` and `scripts/` fit together, from the recordings to a
trained model and its evaluation.

The notebooks in `notebooks/` walk through the pipeline one stage at a time,
in order: recordings and labels, reference matching, encoding and the
dataset, and the model, training and metrics. Run them with the environment
from *Setup* as the kernel.

## Usage

Run these commands from the repo root, with the recordings from 2026-12-04 in
`data/2026-12-04_dark/`.

Train a model with the settings in a run file, here the best so far,
`configs/run_whole_clipping_long_hidden_memory_cosine_40_epochs.toml`:

    uv run scripts/train.py configs/run_whole_clipping_long_hidden_memory_cosine_40_epochs.toml

Its 40 epochs take about half an hour on a CPU. The model, its error after
each epoch and a picture of its output go to
`runs/run_whole_clipping_long_hidden_memory_cosine_40_epochs/`, a folder named after
the run file. Git ignores `runs/`, so trained models stay on your own
computer. With `--wandb` at the end of the command, the run also appears
under the same name in the wandb project `speckle-tracking-snn`.

Evaluate the trained model on the validation recordings, or on the training
recordings with `--set training`. Neither session has test recordings set
aside yet.

    uv run scripts/evaluate.py runs/run_whole_clipping_long_hidden_memory_cosine_40_epochs --set validation

This prints each recording's error and saves it to the run's folder.

Run the tests of the code, which don't need the recordings:

    uv run pytest

### Try your own settings

1. Copy `configs/run_whole_clipping_long_hidden_memory_cosine_40_epochs.toml`
   to a new file in `configs/`, named after what you test, such as
   `run_whole_lower_learning_rate.toml`.
2. Change a setting in the copy, such as `learning_rate`. Changing one at a
   time shows what each does.
3. Train and evaluate it with the commands above, using the new name.

Training refuses a run file whose folder in `runs/` already exists, so that
no earlier result is overwritten. To train it again, rename the run file or
delete the folder.

Which recordings are used for training and validation is set in the split file
that the run file names, such as `configs/split_2026-12-04_dark.toml`.

## Results so far

The best settings so far,
`configs/run_whole_clipping_long_hidden_memory_cosine_40_epochs.toml`,
train on whole recordings, cap the size of each update (gradient clipping),
give the hidden neurons a longer memory, and lower the learning rate along a
cosine over the 40 epochs. With them, the SNN's output follows the vibration
cycle by cycle on the validation recordings at 10.38 and 15.29 Hz, also at
10.38 Hz, a frequency it wasn't trained on. Its output lags the label by
1–5 ms, and its amplitude comes out up to 22% too small.

The error is the root mean square error (RMSE) of the displacement, after
the last epoch, as the range over three training runs that differ only in
their random seed:

| Validation recording | SNN | Always answering 0 |
|---|---|---|
| `A_325.9_F_1.033` | 131–144 µm | 115 µm |
| `A_356.9_F_10.38` | 41–55 µm | 126 µm |
| `A_662.1_F_10.38` | 62–104 µm | 234 µm |
| `A_584.6_F_15.29` | 66–105 µm | 207 µm |

The SNN fails in two cases:

- **Slow vibrations.** At 1 Hz its error is larger than that of always
  answering 0, and it fits the 1 Hz training recording poorly as well.
- **Motion smaller than its noise.** Its output has a noise of at least
  about 40 µm, so on recordings with a smaller amplitude, such as
  `A_52.60_F_4.027` (26 µm), it does worse than always answering 0.

It also underestimates the largest vibrations. On the training recordings
`A_1311_F_4.027` and `A_1678_F_4.027` (656 and 839 µm), its error is smaller
than that of always answering 0, but its amplitude comes out 32–43% too
small.
