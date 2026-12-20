# How the pipeline's files fit together

These diagrams show how the code turns the recordings into a trained model
and its evaluation. File names without a folder are in
`src/speckle_tracking/`. Rectangles are Python files, cylinders are files on
disk. Solid arrows carry data; a dotted arrow points from a module to the
script that uses it.

## The whole pipeline

`recordings.py` to `dataset.py` run for each recording whenever a script builds
a `WindowDataset`: `train.py` for the training and validation sets,
`evaluate.py` for the set it scores.

```mermaid
flowchart TD
    splittoml[("configs/split_*.toml")]
    aedat[("data/&lt;date&gt;_&lt;lighting&gt;/*.aedat4")]
    runtoml[("configs/run_*.toml")]

    splittoml --> splits["splits.py<br>which recordings are in each set"]
    runtoml --> run_config["run_config.py<br>encoding and training settings"]

    splits --> recordings["recordings.py<br>read the events"]
    aedat --> recordings
    recordings --> labels["labels.py<br>fit the sine-wave label"]
    labels --> matching["reference_matching.py<br>camera shift, label sign"]
    matching --> encoding["encoding.py<br>event-count frames, cut into windows"]
    run_config --> encoding
    encoding --> dataset["dataset.py<br>every window of a set, with its labels"]

    dataset --> evaluate["scripts/evaluate.py<br>run the model on one set"]
    dataset --> train["scripts/train.py<br>train on the training set"]
    run_config --> train
    training["training.py<br>loss, one epoch"] -.-> train
    models["models.py<br>ConvSNN"] -.-> train
    train --> runs[("runs/&lt;run name&gt;/<br>model.pt, losses.csv,<br>copies of the run and split files")]

    runs --> evaluate
    models -.-> evaluate
    metrics["metrics.py<br>RMSE, amplitude and phase error"] -.-> evaluate
    evaluate --> csv[("runs/&lt;run name&gt;/evaluation_&lt;set&gt;.csv")]
```

## Inside `train.py` and `evaluate.py`

```mermaid
flowchart TD
    subgraph trainloop ["scripts/train.py, once per epoch"]
        batches["DataLoader over the training windows<br>(shuffled, batch_size)"] --> epoch["training.train_epoch<br>MSE after the warm-up"]
        epoch --> val["training.validation_loss"]
        val --> row[("one row of losses.csv")]
    end
    row -- "after the last epoch" --> save[("model.pt")]

    save --> predict["scripts/evaluate.py<br>ConvSNN on every window of the set"]
    predict --> perrec["per recording, after the warm-up:<br>metrics.rmse, metrics.amplitude_and_phase_error"]
    perrec --> csv[("evaluation_&lt;set&gt;.csv")]
```

## Imports between modules

Each module imports only from the rows below it, so the imports all point
downward and none goes back up.

| Level | Module | Imports from `src/speckle_tracking/` |
|---|---|---|
| scripts | `train.py` | run_config, splits, dataset, models, training |
| scripts | `evaluate.py` | run_config, splits, dataset, models, metrics |
| 3 | `dataset` | reference_matching, encoding, labels, recordings |
| 2 | `reference_matching` | labels, recordings |
| 2 | `metrics` | labels |
| 2 | `run_config` | encoding |
| 1 | `labels` | recordings |
| 1 | `encoding` | recordings |
| 0 | `recordings`, `splits`, `models`, `training` | nothing |
