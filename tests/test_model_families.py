"""Model families whose real networks need downloads, exercised with tiny stand-ins."""

import lightning.pytorch as pl
import torch
from conftest import MetricCaptureLogger, make_loader
from test_models import CLASSES, MULTICLASS, labels, multiclass_keys
from torch import nn

from hakai_ml_train.models import eomt_dino, hab_baseline

OPTIM = {
    "lr_scheduler_class": "torch.optim.lr_scheduler.CosineAnnealingLR",
    "lr_scheduler_opts": {},
}


def test_eomt_logs_multiclass_metrics(run_all_phases, monkeypatch):
    tiny = eomt_dino.DINOv3ViTConfig(num_hidden_layers=6)
    monkeypatch.setattr(
        eomt_dino.DINOv3ViTConfig, "from_pretrained", staticmethod(lambda _: tiny)
    )
    monkeypatch.setattr(eomt_dino, "_load_dinov3_backbone_weights", lambda *a: None)
    monkeypatch.setattr(torch, "compile", lambda m: m)

    model = eomt_dino.EomtDinoSegmentationModel(
        model_opts={"pretrained_model_name_or_path": "tiny"},
        image_size=64,
        num_queries=4,
        num_classes=3,
        class_names=CLASSES,
        ignore_index=-100,
        **OPTIM,
    )
    assert set(run_all_phases(model, labels(3))) == multiclass_keys()


class FakeHabModel(nn.Module):
    """Stands in for a habitat-mapper registry model: numpy in, logits out."""

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(1))

    def _predict(self, x):
        return torch.randn(x.shape[0], 3, *x.shape[2:]).numpy()


def test_habitat_mapper_baseline_logs_test_metrics(monkeypatch):
    """Baselines predict through numpy, so they are only ever run with `test`."""
    monkeypatch.setattr(
        hab_baseline.hab, "model_registry", {("fake", "1"): FakeHabModel()}
    )
    model = hab_baseline.HabitatMapperSegmentationModel(
        model="fake",
        revision="1",
        num_classes=3,
        ignore_index=-100,
        loss=MULTICLASS["loss"],
        loss_opts=MULTICLASS["loss_opts"],
        **OPTIM,
    )
    logger = MetricCaptureLogger()
    trainer = pl.Trainer(accelerator="cpu", logger=logger, enable_progress_bar=False)
    trainer.test(model, dataloaders=make_loader(labels(3)))
    expected = {k for k in multiclass_keys() if k.startswith("test/")}
    assert set(logger.metrics) - {"epoch"} == expected


class FakeProbabilityModel(FakeHabModel):
    """A deployed model whose ONNX graph ends in a softmax, like mussel-rgb."""

    def _predict(self, x):
        return torch.softmax(torch.randn(x.shape[0], 2, *x.shape[2:]), dim=1).numpy()


def test_habitat_mapper_probability_outputs_are_not_softmaxed_again(monkeypatch):
    monkeypatch.setattr(
        hab_baseline.hab, "model_registry", {("probs", "1"): FakeProbabilityModel()}
    )
    model = hab_baseline.HabitatMapperSegmentationModel(
        model="probs",
        revision="1",
        outputs_probabilities=True,
        num_classes=2,
        class_names=("bg", "mussel"),
        ignore_index=-100,
        loss="LovaszLoss",
        loss_opts={"mode": "multiclass", "from_logits": False},
        **OPTIM,
    )
    outputs = model(torch.zeros(1, 3, 8, 8, dtype=torch.uint8))
    torch.testing.assert_close(model._probs(outputs), outputs)
