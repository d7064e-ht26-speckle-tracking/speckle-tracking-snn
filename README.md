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
  frequencies, taken in the dark. `configs/run_dark_baseline.toml` reads 13
  of them.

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

Training logs each run's settings and results to
[Weights & Biases](https://wandb.ai) (wandb), a website for comparing runs.
Create an account there and log in once with `uv run wandb login`. To train
without an account, put `WANDB_MODE=offline` before the training command; the
log then stays in the run's folder.

## Code

[docs/pipeline.md](docs/pipeline.md) shows how the files in
`src/speckle_tracking/` and `scripts/` fit together, from the recordings to a
trained model and its evaluation.

The notebooks in `notebooks/` walk through the pipeline one stage at a time,
in order: recordings and labels, reference matching, encoding and the
dataset, and the model, training and metrics. Run them with the environment
from *Setup* as the kernel.

## Usage

Run these from the repo root. Train a model as a run file in `configs/`
describes; the model, its losses and a picture of its output go to a folder
in `runs/` named after the run file, and the run appears under the same name
in the wandb project `speckle-tracking-snn`:

    uv run scripts/train.py configs/run_first_pipeline.toml

Evaluate the trained model on one set of recordings (`training`,
`validation` or `test`):

    uv run scripts/evaluate.py runs/run_first_pipeline --set validation

Run the tests:

    uv run pytest
