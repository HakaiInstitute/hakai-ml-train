from types import SimpleNamespace

import pytest
import segmentation_models_pytorch as smp
import torch
from torch import nn

from hakai_ml_train.optim import LayerDecayMixin, configure_optimizers
from hakai_ml_train.schedulers import LinearWarmupCosineDecayLR


class Module(nn.Module):
    """Stand-in for a LightningModule: hparams + trainer, as configure_optimizers reads."""

    def __init__(self, net: nn.Module, **hparams):
        super().__init__()
        self.model = net
        defaults = {
            "optimizer_class": "torch.optim.AdamW",
            "optimizer_opts": {"lr": 1e-3, "weight_decay": 0.01},
            "lr_scheduler_class": "torch.optim.lr_scheduler.OneCycleLR",
            "lr_scheduler_opts": {"max_lr": 1e-3},
            "lr_scheduler_interval": "step",
            "lr_scheduler_monitor": None,
        }
        self.hparams = SimpleNamespace(**(defaults | hparams))
        self.trainer = SimpleNamespace(max_epochs=4, estimated_stepping_batches=100)


class ViTModule(LayerDecayMixin, Module):
    backbone_module_path = "model.encoder.model"


def small_cnn():
    return nn.Sequential(nn.Conv2d(3, 4, 3), nn.BatchNorm2d(4), nn.Conv2d(4, 2, 1))


def tiny_vit():
    return smp.create_model(
        "DPT",
        encoder_name="tu-vit_tiny_patch16_224",
        encoder_weights=None,
        classes=2,
        dynamic_img_size=True,
    )


def test_norm_and_bias_params_get_no_weight_decay():
    module = Module(small_cnn())
    groups = configure_optimizers(module)["optimizer"].param_groups
    decay, no_decay = groups
    assert decay["weight_decay"] == 0.01
    assert no_decay["weight_decay"] == 0.0
    conv_weights = {id(module.model[0].weight), id(module.model[2].weight)}
    assert {id(p) for p in decay["params"]} == conv_weights


def test_total_steps_injected_for_step_interval():
    config = configure_optimizers(Module(small_cnn()))
    assert config["lr_scheduler"]["scheduler"].total_steps == 100
    assert config["lr_scheduler"]["interval"] == "step"


def test_t_max_uses_epochs_for_epoch_interval():
    module = Module(
        small_cnn(),
        lr_scheduler_class="torch.optim.lr_scheduler.CosineAnnealingLR",
        lr_scheduler_opts={},
        lr_scheduler_interval="epoch",
    )
    assert configure_optimizers(module)["lr_scheduler"]["scheduler"].T_max == 4


def test_monitor_passed_through():
    module = Module(
        small_cnn(),
        lr_scheduler_class="torch.optim.lr_scheduler.ReduceLROnPlateau",
        lr_scheduler_opts={},
        lr_scheduler_interval="epoch",
        lr_scheduler_monitor="val/loss",
    )
    assert configure_optimizers(module)["lr_scheduler"]["monitor"] == "val/loss"


@pytest.mark.xfail(
    strict=True,
    reason="Known bug: timm's ViT group_matcher gives the unused classification "
    "head its own level, adding a phantom decay step to every backbone LR.",
)
def test_layer_decay_scales_backbone_lrs():
    module = ViTModule(
        tiny_vit(),
        optimizer_class="timm.optim.create_optimizer_v2",
        optimizer_opts={"opt": "adamw", "lr": 1e-3, "layer_decay": 0.5},
    )
    config = configure_optimizers(module)
    lrs = {g["lr"] for g in config["optimizer"].param_groups}
    # stem + 12 blocks + top (decoder/head), each one decay step apart
    assert len(lrs) == 14
    assert max(lrs) == pytest.approx(1e-3)
    assert min(lrs) == pytest.approx(1e-3 * 0.5**13)
    # OneCycleLR gets one max_lr per group so the scaling survives the schedule
    max_lrs = config["lr_scheduler"]["scheduler"].optimizer.param_groups
    assert {g["max_lr"] for g in max_lrs} == lrs


def test_layer_decay_without_group_matcher_fails_loudly():
    module = Module(
        small_cnn(),
        optimizer_class="timm.optim.create_optimizer_v2",
        optimizer_opts={"opt": "adamw", "lr": 1e-3, "layer_decay": 0.5},
    )
    with pytest.raises(ValueError, match="group_matcher"):
        configure_optimizers(module)


def test_warmup_cosine_schedule():
    param = nn.Parameter(torch.zeros(1))
    opt = torch.optim.SGD([param], lr=1.0)
    sched = LinearWarmupCosineDecayLR(opt, total_steps=10, warmup_steps=2, min_lr=0.1)
    lrs = []
    for _ in range(10):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    assert lrs[0] == 0.0
    assert lrs[2] == pytest.approx(1.0)
    assert lrs[-1] > 0.1
    assert all(a >= b for a, b in zip(lrs[2:], lrs[3:], strict=False))


def test_warmup_requires_exactly_one_of_steps_or_epochs():
    opt = torch.optim.SGD([nn.Parameter(torch.zeros(1))], lr=1.0)
    with pytest.raises(ValueError):
        LinearWarmupCosineDecayLR(opt, total_steps=10)
