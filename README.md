# Hakai ML Train

Training code for the semantic segmentation models used by
[Habitat-Mapper](https://github.com/HakaiInstitute/habitat-mapper): kelp, mussels,
gooseneck barnacles and eelgrass in drone and satellite imagery.

Training is driven by the [PyTorch Lightning CLI](https://lightning.ai/docs/pytorch/stable/cli/lightning_cli.html).
Every run is fully described by one YAML file in `configs/`, which names the
model class, the data module class, the augmentation pipeline and the trainer
settings.

## Setup

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --all-groups     # create .venv with runtime and dev dependencies
source .venv/bin/activate
pre-commit install       # optional: run ruff on commit
```

## Repository layout

```
trainer.py                       Lightning CLI entry point
configs/<dataset>/<model>.yaml   One file per experiment
src/hakai_ml_train/
  models/                        LightningModules
    base.py                        Shared training loop, loss, metrics
    smp.py                         segmentation-models-pytorch (most configs)
    tv.py                          torchvision segmentation models
    terratorch.py                  TerraTorch / DOFA (multispectral)
    eomt_dino.py                   EoMT on a DINOv3 backbone
    hab_baseline.py                Score deployed Habitat-Mapper models (baselines)
  optim.py                       Optimizer + LR scheduler construction, layer-wise LR decay
  schedulers.py                  Custom LR schedulers
  losses.py                      Loss functions selectable by name in configs
  data.py                        Data modules: shared base, NPZ chips, HuggingFace Hub datasets
  scene_data.py                  SceneDataModule: sample patches directly from GeoTIFF/COG mosaics
  labels.py                      Label remapping used by data prep and every data module
  diff_config.py                 Show what one config changes relative to another
  transforms.py                  Reference Albumentations pipelines
  callbacks.py                   Extra Lightning callbacks
  prepare/                       Dataset preparation scripts
  deploy/export.py               Export trained checkpoints to ONNX / TorchScript
notebooks/                       Exploratory marimo/Jupyter notebooks
```

## Data

There are two ways to feed data to a model.

### Option A: pre-chipped NPZ dataset (`hakai_ml_train.data.DataModule`)

Raw data layout:

```
raw_data/{train,val,test}/images/<name>.tif
raw_data/{train,val,test}/labels/<name>.tif   # same name, extent and resolution as the image
```

Tile it into chips:

```bash
python -m hakai_ml_train.prepare.make_chip_dataset <raw_data_dir> <output_dir> \
  --size 224 --stride 224 --num_bands 3 --remap 0 -100 1 2
```

`--remap` is a list where **position = stored label value, entry = new value**.
Any stored value not covered by the list becomes `-100` (ignored). For example,
`0 -100 1 2` maps `0→0` (bg), `1→-100` (ignore), `2→1`, `3→2`.

Optional clean-up and statistics:

```bash
python -m hakai_ml_train.prepare.remove_bg_only_tiles <output_dir>/train
python -m hakai_ml_train.prepare.remove_tiles_with_nodata_areas <output_dir>/train --num_channels 3
python -m hakai_ml_train.prepare.channel_stats <output_dir>/train --max_pixel_val 255.0
```

Every data module also accepts a `label_remap` dict (stored value → training
target, unlisted values unchanged) applied when samples are loaded, so one
dataset can serve several label schemes.

`hakai_ml_train.data.WebDataModule` takes the same arguments but reads chips
from a HuggingFace Hub dataset (pass the repo id as each `*_chip_dir`).

### Option B: train straight from mosaics (`hakai_ml_train.scene_data.SceneDataModule`)

Expects `<root>/{train,val,test}/{images,labels}/<name>_<YYYYMMDD>.tif`. Training
patches are sampled randomly each epoch (optionally biased toward foreground);
validation and test use a fixed non-overlapping grid. See the module docstring
and `configs/kelp-rgb/segformer_b3_species_torchgeo.yaml`.

## Training

```bash
python trainer.py fit  --config configs/kelp-rgb/segformer_b3.yaml
python trainer.py fit  --config configs/kelp-rgb/segformer_b3.yaml --ckpt_path checkpoints/last.ckpt  # resume
python trainer.py test --config configs/kelp-rgb/segformer_b3.yaml --ckpt_path <best>.ckpt
```

Any config value can be overridden on the command line, e.g.
`--data.init_args.batch_size 2`. Use `--print_config` to see the fully resolved
config.

### Anatomy of a config

```yaml
seed_everything: 42

model:
  class_path: hakai_ml_train.models.smp.SMPSegmentationModel
  init_args:
    architecture: Segformer            # any smp architecture
    encoder_name: mit_b3               # any smp encoder, or tu-<timm name>
    model_opts:                        # passed through to smp.create_model
      encoder_weights: imagenet
      in_channels: 3
    num_classes: 3                     # 1 = binary
    class_names: [bg, macro, nereo]    # used in per-class metric names
    ignore_index: &ignore_index -100
    loss: LovaszLoss                   # a name exported by hakai_ml_train.losses
    loss_opts: {mode: multiclass, ignore_index: *ignore_index, from_logits: true}
    optimizer_class: torch.optim.AdamW # any dotted path; see "Optimizers" below
    optimizer_opts: {lr: 3e-4, weight_decay: 0.01}
    lr_scheduler_class: torch.optim.lr_scheduler.OneCycleLR
    lr_scheduler_opts: {max_lr: 3e-4, pct_start: 0.1}
    lr_scheduler_interval: step

data:
  class_path: hakai_ml_train.data.DataModule
  init_args:
    train_chip_dir: /path/to/chips/train
    val_chip_dir: /path/to/chips/val
    test_chip_dir: /path/to/chips/test
    batch_size: 3
    train_transforms: {...}            # serialized Albumentations pipeline (A.to_dict)
    test_transforms: {...}

trainer:                               # any lightning.Trainer argument
  precision: bf16-mixed
  max_epochs: 500
  logger:
    - class_path: lightning.pytorch.loggers.WandbLogger
      init_args: {entity: hakai, project: kom-kelp-rgb, name: segformer_b3, group: Jul2025}
  callbacks:
    - class_path: lightning.pytorch.callbacks.ModelCheckpoint
      init_args: {monitor: val/iou_epoch, mode: max, save_top_k: 2, save_last: true}
```

The augmentation pipeline lives in each config on purpose: every config is a
self-contained record of one experiment, so tweaking augmentations for one run
never changes another. Pipelines only list arguments that differ from
Albumentations' defaults (plus every `p`), so a tweak is easy to spot; the
locked Albumentations version in `uv.lock` pins what those defaults are.
`hakai_ml_train/transforms.py` holds reference pipelines you can serialize into
a new config with `A.to_dict`.

To see what one experiment changes relative to another:

```bash
python -m hakai_ml_train.diff_config configs/kelp-rgb/segformer_b3.yaml configs/kelp-rgb/upernet_mit_b3.yaml
```

Dataset paths in configs are relative to the repository root, under `data/`.
Put datasets there or symlink them in, e.g. `ln -s /path/to/datasets/* data/`.
Only DVC pointer files under `data/` are tracked by git.

### Model classes

Every model class shares one training loop (`models/base.py`: loss, metrics,
checkpoint loading, backbone freezing, optimizers); a model family only decides
how its network is built. `num_classes: 1` gives a binary model, anything larger
a multiclass one.

| Class | Network |
|---|---|
| `models.smp.SMPSegmentationModel` | segmentation-models-pytorch (`architecture` + `encoder_name`) |
| `models.tv.TorchvisionSegmentationModel` | torchvision's model zoo, e.g. `lraspp` + `mobilenet_v3_large` |
| `models.terratorch.TerraTorchSegmentationModel` | TerraTorch encoder/decoder, e.g. DOFA for 8-band PlanetScope |
| `models.eomt_dino.EomtDinoSegmentationModel` | EoMT on a DINOv3 backbone (uses its own mask loss) |
| `models.smp.SMPKelpSpeciesSegmentationModel`, `models.tv.TorchvisionKelpSpeciesSegmentationModel` | Kelp species with an extra "kelp of unknown species" label (`unknown_index`) |
| `models.hab_baseline.HabitatMapper*Model` | Score a deployed Habitat-Mapper model on a dataset (`trainer.py validate` / `test`); see `configs/*/hab_baseline.yaml` |

The older `*BinarySegmentationModel` / `*MulticlassSegmentationModel` names
still resolve, so older configs and checkpoints load.

### Metrics

Every model logs `<phase>/loss` per step, and for `phase` in train, val and test:

- Binary: `<phase>/<metric>` per step and `<phase>/<metric>_epoch` over the
  epoch, for accuracy, iou, recall, precision and f1.
- Multiclass: per class, `<phase>/<metric>_<class>` per step and
  `<phase>/<metric>_epoch/<class>` over the epoch; plus `<phase>/accuracy(_epoch)`
  and `<phase>/<metric>_epoch`, the mean over classes **excluding background**.

Checkpointing and early stopping monitor `val/iou_epoch`.

### Optimizers and layer-wise LR decay

`optimizer_class` is any importable dotted path. Parameter groups are built so
norm layers and biases get no weight decay. To use layer-wise LR decay on a
ViT backbone (`tu-vit_*`, `tu-deit_*`, DINOv3, DOFA), use timm's factory:

```yaml
optimizer_class: timm.optim.create_optimizer_v2
optimizer_opts: {opt: adamw, lr: 3e-4, weight_decay: 0.01, layer_decay: 0.75}
```

Schedulers that need the run length (`total_steps`, `T_max`,
`steps_per_epoch`) have it filled in automatically. See `optim.py`.

## Exporting a trained model

```bash
python -m hakai_ml_train.deploy.export <config.yaml> <checkpoint.ckpt> model.onnx
python -m hakai_ml_train.deploy.export <config.yaml> <checkpoint.ckpt> model.pt   # TorchScript
```

The format follows the output suffix (or pass `--format`). ONNX exports the
model's `forward` with dynamic batch and spatial dimensions; see `--help` for
`--no-dynamic-spatial`, `--no-dynamo` and `--min-image-size`. TorchScript
scripts the bare network without the Lightning wrapper. Training-time weight
paths in the config (`ckpt_path`, `pt_path`) are ignored; the checkpoint
supplies the weights.

## Development

```bash
uv run pytest                      # fast CPU tests; no data or downloads needed
ruff check --fix . && ruff format .
pre-commit run --all-files
```

Conventions:

- `-100` is the ignore index everywhere (label remapping, losses, metrics).
- RGB models normalize with ImageNet statistics; compute statistics for other
  sensors with `prepare/channel_stats.py`.
- Runs log to Weights & Biases under the `hakai` entity, project
  `kom-<dataset>`. Ask Taylor Denouden for access.
