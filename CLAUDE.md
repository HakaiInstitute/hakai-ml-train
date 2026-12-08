# CLAUDE.md

Training code for Habitat-Mapper segmentation models. Read `README.md` for the
repository layout, commands, config anatomy and model classes; this file only
holds what the README and code don't make obvious.

## Running things

- Use `uv run` (or the `.venv`); the package is `hakai_ml_train`, so scripts run
  as `python -m hakai_ml_train.<module>`.
- Tests: `uv run pytest`. They run on CPU with tiny randomly initialised models
  and never download weights. `tests/test_models.py` pins every logged metric
  name; update it deliberately when metric names change.

## Conventions that aren't enforced by code

- **Configs are experiment records.** Each YAML in `configs/` is self-contained,
  including its full augmentation pipeline. A tweak for one experiment goes in
  that file (or a new file), never in shared state other configs read.
  Pipelines omit default-valued arguments but always keep `p`; dataset paths
  are repo-relative under `data/`.
- **Metric names are an interface.** `val/iou_epoch` is what `ModelCheckpoint`
  and `EarlyStopping` monitor in every config, and W&B dashboards key on the
  rest. Renaming a logged metric is a breaking change.
- **Checkpoint compatibility.** Released checkpoints store `state_dict` keys
  under `model.` and hparams keyed by the model class's `__init__` arguments.
  Keep both loadable when refactoring a model class.
- `-100` is the ignore index everywhere.
