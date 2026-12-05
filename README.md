# speckle-tracking-snn

## Data

The recordings are too large for GitHub, so they are stored in a
[shared OneDrive folder](https://ltuse-my.sharepoint.com/:f:/g/personal/osceng-8_student_ltu_se/IgANmWQVmrXlRpa5VOpbJpqgAauqC70TAN9h2jOl5NbKEu0?e=RCEVMr),
which requires signing in with an LTU account. Download them into `data/`,
which Git ignores.

## Setup

Install [uv](https://docs.astral.sh/uv/), then run `uv sync` in the repo
root. It creates the Python environment in `.venv/` with the versions
pinned in `uv.lock`.

## Code

[docs/pipeline.md](docs/pipeline.md) shows how the files in
`src/speckle_tracking/` and `scripts/` fit together, from the recordings to a
trained model and its evaluation.
