"""The training loop shared by every segmentation model in this package.

`SegmentationModel` owns everything that is the same across model families:
loss, metrics and their logged names, checkpoint loading, backbone freezing,
and optimizer construction. A model family subclasses it and implements
`_create_model()`; a few override `_step()` when their loss or outputs differ.
"""

from typing import Any

import lightning.pytorch as pl
import torch
import torchmetrics as tm
import torchmetrics.classification as fm
from torch import nn

from hakai_ml_train import losses
from hakai_ml_train.optim import configure_optimizers

PHASES = ("train", "val", "test")
#: Metrics reported per class for multiclass models.
PER_CLASS_METRICS = ("iou", "recall", "precision", "f1")


class SegmentationModel(pl.LightningModule):
    """Semantic segmentation training loop. Subclasses build the network.

    Binary or multiclass is set by ``num_classes``: ``1`` is binary (one logit,
    sigmoid), anything larger is multiclass (softmax).

    Logged metrics, for ``phase`` in train/val/test:

    - ``<phase>/loss`` every step.
    - Binary: ``<phase>/<metric>`` per step and ``<phase>/<metric>_epoch`` over
      the epoch, for accuracy, iou, recall, precision and f1.
    - Multiclass: per step ``<phase>/accuracy``, ``<phase>/<metric>_<class>``
      and ``<phase>/iou``; over the epoch ``<phase>/accuracy_epoch``,
      ``<phase>/<metric>_epoch/<class>`` and ``<phase>/<metric>_epoch``. The
      unsuffixed iou/recall/precision/f1 values are means over the classes
      **excluding background** (class 0).

    Configs monitor ``val/iou_epoch``; treat these names as an interface.
    """

    def __init__(
        self,
        num_classes: int = 2,
        class_names: tuple[str, ...] = ("bg", "macro", "nereo"),
        ignore_index: int | None = None,
        loss: str | None = None,
        loss_opts: dict[str, Any] | None = None,
        optimizer_class: str = "torch.optim.AdamW",
        optimizer_opts: dict[str, Any] | None = None,
        lr_scheduler_class: str = "torch.optim.lr_scheduler.OneCycleLR",
        lr_scheduler_opts: dict[str, Any] | None = None,
        lr_scheduler_interval: str = "step",
        lr_scheduler_monitor: str | None = None,
        ckpt_path: str | None = None,
        freeze_backbone: bool = False,
    ):
        """
        Args:
            num_classes: Model outputs. 1 for binary, otherwise one per class
                including background.
            class_names: Names used in per-class metric keys (multiclass only);
                must have ``num_classes`` entries.
            ignore_index: Target value excluded from metrics.
            loss: Name of a loss in `hakai_ml_train.losses`.
            loss_opts: Keyword arguments for the loss.
            optimizer_class, optimizer_opts, lr_scheduler_class,
            lr_scheduler_opts, lr_scheduler_interval, lr_scheduler_monitor:
                See `hakai_ml_train.optim.configure_optimizers`.
            ckpt_path: Lightning checkpoint to initialise all weights from.
            freeze_backbone: Stop gradients to `backbone`.
        """
        super().__init__()
        # Collects the init args of every subclass in the chain too.
        self.save_hyperparameters()
        self.is_binary = num_classes == 1
        self.class_names = tuple(class_names)
        if not self.is_binary and len(self.class_names) != num_classes:
            raise ValueError(
                f"class_names has {len(self.class_names)} entries "
                f"({', '.join(self.class_names)}) but num_classes is {num_classes}."
            )

        self.model = self._create_model()
        if ckpt_path is not None:
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            self.load_state_dict(ckpt["state_dict"])
        if freeze_backbone:
            self._freeze_backbone()

        self.loss_fn = losses.__dict__[loss](**(loss_opts or {})) if loss else None

        for phase in PHASES:
            setattr(self, f"{phase}_metrics", self._make_metrics(prefix=f"{phase}/"))

    # --- Hooks for subclasses ------------------------------------------------

    def _create_model(self) -> nn.Module:
        """Build the network. Read constructor arguments from ``self.hparams``."""
        raise NotImplementedError

    @property
    def backbone(self) -> nn.Module:
        """The pretrained feature extractor, frozen by ``freeze_backbone``."""
        return self.model.encoder

    def _freeze_backbone(self) -> None:
        for p in self.backbone.parameters():
            p.requires_grad = False

    @property
    def in_channels(self) -> int:
        """Input bands the network expects."""
        return (self.hparams.get("model_opts") or {}).get("in_channels", 3)

    def example_input(self, batch_size: int = 2) -> torch.Tensor:
        """A random input batch of the shape the model was trained on, for export."""
        size = self.hparams.get("image_size", 640)
        return torch.rand(batch_size, self.in_channels, size, size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return logits, (B, C, H, W)."""
        return self.model(x)

    def _probs(self, outputs: torch.Tensor) -> torch.Tensor:
        """Map `forward` outputs to what the metrics expect."""
        if self.is_binary:
            return torch.sigmoid(outputs).squeeze(1)
        return torch.softmax(outputs, dim=1)

    def _step(
        self, x: torch.Tensor, y: torch.Tensor, phase: str
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
        """Run one batch.

        Returns ``(losses, probs, targets)``: ``losses`` maps a name to a value
        to log as ``<phase>/<name>`` and must include ``"loss"``, the value
        optimised; ``probs`` and ``targets`` feed the metrics.
        """
        outputs = self(x)
        target = y.long().unsqueeze(1) if self.is_binary else y.long()
        # Explicitly compute loss in f32 (not bf16, etc.)
        loss = self.loss_fn(outputs.float(), target)
        return {"loss": loss}, self._probs(outputs), y

    # --- Metrics -------------------------------------------------------------

    def _make_metrics(self, prefix: str) -> tm.MetricCollection:
        kwargs = {
            "task": "binary" if self.is_binary else "multiclass",
            "num_classes": self.hparams.num_classes,
            "ignore_index": self.hparams.ignore_index,
        }
        per_class = {} if self.is_binary else {"average": "none"}
        return tm.MetricCollection(
            {
                "accuracy": fm.Accuracy(**kwargs),
                "iou": fm.JaccardIndex(**kwargs, **per_class),
                "recall": fm.Recall(**kwargs, **per_class),
                "precision": fm.Precision(**kwargs, **per_class),
                "f1": fm.F1Score(**kwargs, **per_class),
            },
            prefix=prefix,
        )

    def _named_values(
        self, values: dict[str, torch.Tensor], phase: str, epoch: bool
    ) -> dict[str, torch.Tensor]:
        """Turn computed metrics into logged names (see the class docstring)."""
        suffix = "_epoch" if epoch else ""
        if self.is_binary:
            return {f"{k}{suffix}": v for k, v in values.items()}

        named = {f"{phase}/accuracy{suffix}": values[f"{phase}/accuracy"]}
        for metric in PER_CLASS_METRICS:
            per_class = values[f"{phase}/{metric}"]
            for i, name in enumerate(self.class_names):
                key = (
                    f"{phase}/{metric}_epoch/{name}"
                    if epoch
                    else f"{phase}/{metric}_{name}"
                )
                named[key] = per_class[i]
            if epoch or metric == "iou":
                named[f"{phase}/{metric}{suffix}"] = per_class[1:].mean()
        return named

    # --- Lightning hooks -----------------------------------------------------

    def _phase_step(self, batch, phase: str) -> torch.Tensor:
        x, y = batch
        step_losses, probs, targets = self._step(x, y, phase)
        self.log_dict(
            {f"{phase}/{k}": v for k, v in step_losses.items()},
            prog_bar=(phase == "train"),
            sync_dist=True,
        )
        values = getattr(self, f"{phase}_metrics")(probs, targets)
        self.log_dict(self._named_values(values, phase, epoch=False), sync_dist=True)
        return step_losses["loss"]

    def _log_epoch_metrics(self, phase: str) -> None:
        metrics = getattr(self, f"{phase}_metrics")
        values = self._named_values(metrics.compute(), phase, epoch=True)
        self.log_dict(values, sync_dist=True)
        metrics.reset()

    def training_step(self, batch, batch_idx: int):
        return self._phase_step(batch, "train")

    def validation_step(self, batch, batch_idx: int):
        return self._phase_step(batch, "val")

    def test_step(self, batch, batch_idx: int):
        return self._phase_step(batch, "test")

    def on_train_epoch_end(self) -> None:
        self._log_epoch_metrics("train")

    def on_validation_epoch_end(self) -> None:
        self._log_epoch_metrics("val")

    def on_test_epoch_end(self) -> None:
        self._log_epoch_metrics("test")

    def configure_optimizers(self):
        return configure_optimizers(self)
