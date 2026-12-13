# speckle-tracking-snn

## Data

The recordings are too large for GitHub, so they are stored in a
[shared OneDrive folder](https://ltuse-my.sharepoint.com/:f:/g/personal/osceng-8_student_ltu_se/IgANmWQVmrXlRpa5VOpbJpqgAauqC70TAN9h2jOl5NbKEu0?e=RCEVMr),
which requires signing in with an LTU account. Download them into `data/`,
which Git ignores, keeping each recording session in its own folder:

- `data/2026-12-01_lights_on/`: six recordings taken with the room lights
  on. The run files in `configs/` read these.
- `data/2026-12-04_dark/`: 20 recordings at varied amplitudes and
  frequencies, taken in the dark. No run file reads these yet.

## Setup

Install [uv](https://docs.astral.sh/uv/), then run `uv sync` in the repo
root. It creates the Python environment in `.venv/` with the versions
pinned in `uv.lock`.

## Code

[docs/pipeline.md](docs/pipeline.md) shows how the files in
`src/speckle_tracking/` and `scripts/` fit together, from the recordings to a
trained model and its evaluation.

## Usage

Run these from the repo root. Train a model as a run file in `configs/`
describes; the model and its losses go to a folder in `runs/` named after
the run file:

    uv run scripts/train.py configs/run_first_pipeline.toml

Evaluate the trained model on one set of recordings (`training`,
`validation` or `test`):

    uv run scripts/evaluate.py runs/run_first_pipeline --set validation

Run the tests:

    uv run pytest
