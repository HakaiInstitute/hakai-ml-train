"""Logged metric names are an interface: configs monitor them and W&B keys on them.

These tests pin the exact set of names each model class logs over a train,
validation and test epoch, so any change to them shows up in review.
"""

import pytest
import torch

from hakai_ml_train.models import smp, tv

PHASES = ("train", "val", "test")
METRICS = ("iou", "recall", "precision", "f1")
CLASSES = ("bg", "macro", "nereo")

COMMON = {
    "architecture": "Unet",
    "encoder_name": "resnet18",
    "model_opts": {"encoder_weights": None, "in_channels": 3},
    "ignore_index": -100,
    "lr_scheduler_class": "torch.optim.lr_scheduler.CosineAnnealingLR",
    "lr_scheduler_opts": {},
}
MULTICLASS = {
    **COMMON,
    "num_classes": 3,
    "loss": "LovaszLoss",
    "loss_opts": {"mode": "multiclass", "ignore_index": -100},
}


def labels(num_values: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(0)
    y = torch.randint(0, num_values, (4, 64, 64), generator=gen)
    y[:, :4] = -100
    return y


def binary_keys() -> set[str]:
    step = {f"{p}/{m}" for p in PHASES for m in ("accuracy", *METRICS, "loss")}
    epoch = {f"{p}/{m}_epoch" for p in PHASES for m in ("accuracy", *METRICS)}
    return step | epoch


def multiclass_keys() -> set[str]:
    step = {f"{p}/{m}" for p in PHASES for m in ("accuracy", "iou", "loss")}
    step |= {f"{p}/{m}_{c}" for p in PHASES for m in METRICS for c in CLASSES}
    epoch = {f"{p}/{m}_epoch" for p in PHASES for m in ("accuracy", *METRICS)}
    epoch |= {f"{p}/{m}_epoch/{c}" for p in PHASES for m in METRICS for c in CLASSES}
    return step | epoch


def kelp_species_keys() -> set[str]:
    extra = {f"{p}/{m}" for p in PHASES for m in ("loss_species", "loss_presence")}
    extra |= {f"{p}/presence_{m}_epoch" for p in PHASES for m in ("iou", "f1")}
    return multiclass_keys() | extra


def test_binary_metric_names(run_all_phases):
    model = smp.SMPSegmentationModel(
        **COMMON, num_classes=1, loss="DiceLoss", loss_opts={"mode": "binary"}
    )
    logged = run_all_phases(model, labels(2))
    assert set(logged) == binary_keys()


@pytest.mark.parametrize(
    "model_cls",
    [smp.SMPSegmentationModel, tv.TorchvisionSegmentationModel],
)
def test_multiclass_metric_names(run_all_phases, model_cls):
    kwargs = dict(MULTICLASS)
    if model_cls is tv.TorchvisionSegmentationModel:
        kwargs.update(
            architecture="lraspp",
            encoder_name="mobilenet_v3_large",
            model_opts={"weights": None, "weights_backbone": None},
        )
    logged = run_all_phases(model_cls(**kwargs), labels(3))
    assert set(logged) == multiclass_keys()


def test_multiclass_summary_iou_excludes_background(run_all_phases):
    model = smp.SMPSegmentationModel(**MULTICLASS)
    logged = run_all_phases(model, labels(3))
    fg_mean = (logged["val/iou_epoch/macro"] + logged["val/iou_epoch/nereo"]) / 2
    assert logged["val/iou_epoch"] == pytest.approx(fg_mean)


def test_kelp_species_metric_names(run_all_phases):
    model = smp.SMPKelpSpeciesSegmentationModel(**MULTICLASS, unknown_index=3)
    logged = run_all_phases(model, labels(4))
    assert set(logged) == kelp_species_keys()


def test_kelp_species_ignores_unknown_species_for_species_loss():
    model = smp.SMPKelpSpeciesSegmentationModel(**MULTICLASS, unknown_index=3)
    y = torch.tensor([[0, 1, 2, 3, -100]])
    species, presence = model._targets(y)
    assert species.tolist() == [[0, 1, 2, -100, -100]]
    assert presence.tolist() == [[0, 1, 1, 1, -100]]


def test_state_dict_keys_are_prefixed_with_model():
    """Released checkpoints store the network under `model.`."""
    model = smp.SMPSegmentationModel(**MULTICLASS)
    net_keys = {
        k for k in model.state_dict() if not k.startswith(("train_", "val_", "test_"))
    }
    assert net_keys
    assert all(k.startswith("model.") for k in net_keys)


def test_class_names_must_match_num_classes():
    with pytest.raises(ValueError, match="class_names"):
        smp.SMPSegmentationModel(**MULTICLASS | {"class_names": ("bg", "kelp")})


def test_legacy_class_names_still_resolve():
    """Older configs and checkpoints name the binary/multiclass classes."""
    assert smp.SMPBinarySegmentationModel is smp.SMPSegmentationModel
    assert smp.SMPMulticlassSegmentationModel is smp.SMPSegmentationModel
    assert tv.TorchvisionMulticlassSegmentationModel is tv.TorchvisionSegmentationModel
