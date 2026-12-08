from typing import Any

import segmentation_models_pytorch as smp
import torch
import torchmetrics as tm
import torchmetrics.classification as fm
from huggingface_hub import PyTorchModelHubMixin
from segmentation_models_pytorch.losses import LovaszLoss

from hakai_ml_train.models.base import PHASES, SegmentationModel
from hakai_ml_train.optim import LayerDecayMixin


class SMPSegmentationModel(
    SegmentationModel,
    PyTorchModelHubMixin,
    LayerDecayMixin,
    library_name="habitat_mapper",
    tags=["pytorch", "kelp", "segmentation", "drones", "remote-sensing"],
    repo_url="https://github.com/HakaiInstitute/habitat-mapper",
    docs_url="https://habitat-mapper.readthedocs.io/",
):
    """A segmentation-models-pytorch network (binary if ``num_classes == 1``).

    Args:
        architecture: smp architecture name, e.g. ``Segformer``, ``UnetPlusPlus``.
        encoder_name: smp encoder, or ``tu-<timm model>`` for any timm backbone.
        model_opts: Extra keyword arguments for ``smp.create_model``.
        pt_path: Raw state dict to load into the timm backbone
            (``model.encoder.model``); ignored when ``ckpt_path`` is set.
        use_checkpointing: Enable gradient checkpointing in the encoder.
        **kwargs: See `SegmentationModel`.
    """

    # timm-universal SMP encoders (`tu-*`) hold the backbone at `.encoder.model`.
    backbone_module_path = "model.encoder.model"

    def __init__(
        self,
        architecture: str,
        encoder_name: str,
        model_opts: dict[str, Any],
        pt_path: str | None = None,
        use_checkpointing: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if pt_path is not None and self.hparams.get("ckpt_path") is None:
            self.model.encoder.model.load_state_dict(torch.load(pt_path))
        if use_checkpointing:
            self._enable_encoder_checkpointing()

    def _create_model(self) -> torch.nn.Module:
        return smp.create_model(
            arch=self.hparams.architecture,
            encoder_name=self.hparams.encoder_name,
            classes=self.hparams.num_classes,
            **self.hparams.model_opts,
        )

    def _enable_encoder_checkpointing(self) -> None:
        encoder = self.model.encoder
        # HuggingFace-backed encoders (mit_b*, swin_*, etc.)
        if hasattr(encoder, "model") and hasattr(
            encoder.model, "gradient_checkpointing_enable"
        ):
            encoder.model.gradient_checkpointing_enable()
        # timm backbones with native support
        elif hasattr(encoder, "gradient_checkpointing_enable"):
            encoder.gradient_checkpointing_enable()


class KelpSpeciesMixin:
    """Kelp species training that also learns from kelp of unknown species.

    Targets are ``0`` bg, ``1..num_classes-1`` species, ``unknown_index`` kelp of
    unknown species, and ``ignore_index``. The loss adds two terms:

    1. ``loss`` (e.g. multiclass Lovasz) over pixels whose class is known.
    2. A binary Lovasz hinge on kelp vs. background over every labelled pixel,
       unknown species included, with kelp logit ``logsumexp(species) - bg``.

    An unknown-species pixel therefore only costs something when the model calls
    it background, and the model isn't pushed toward either species.

    Species metrics ignore unknown-species pixels. ``presence_iou`` and
    ``presence_f1`` score kelp vs. background over every kelp class, and are
    logged per epoch as ``<phase>/presence_<metric>_epoch``.
    """

    def __init__(
        self, *args, unknown_index: int = 3, presence_loss_weight: float = 1.0, **kwargs
    ):
        super().__init__(*args, **kwargs)
        ignore = self.hparams.ignore_index
        self.presence_loss_fn = LovaszLoss(
            mode="binary", ignore_index=ignore, from_logits=True
        )
        presence = tm.MetricCollection(
            {
                "presence_iou": fm.BinaryJaccardIndex(ignore_index=ignore),
                "presence_f1": fm.BinaryF1Score(ignore_index=ignore),
            }
        )
        for phase in PHASES:
            setattr(
                self, f"{phase}_presence_metrics", presence.clone(prefix=f"{phase}/")
            )

    def _targets(self, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Split targets into species (unknown ignored) and kelp presence."""
        ignore = self.hparams.ignore_index
        species = y.masked_fill(y == self.hparams.unknown_index, ignore)
        presence = torch.where(y == ignore, ignore, (y > 0).long())
        return species, presence

    def _step(self, x, y, phase):
        logits = self(x)
        species, presence = self._targets(y.long())

        # Explicitly compute loss in f32 (not bf16, etc.)
        logits_f32 = logits.float()
        kelp_logit = torch.logsumexp(logits_f32[:, 1:], dim=1) - logits_f32[:, 0]
        loss_species = self.loss_fn(logits_f32, species)
        loss_presence = self.presence_loss_fn(kelp_logit.unsqueeze(1), presence)
        loss = loss_species + self.hparams.presence_loss_weight * loss_presence

        with torch.no_grad():
            kelp_pred = (logits.argmax(dim=1) > 0).long()
            getattr(self, f"{phase}_presence_metrics").update(kelp_pred, presence)

        losses = {
            "loss": loss,
            "loss_species": loss_species,
            "loss_presence": loss_presence,
        }
        return losses, self._probs(logits), species

    def _log_epoch_metrics(self, phase: str) -> None:
        super()._log_epoch_metrics(phase)
        presence = getattr(self, f"{phase}_presence_metrics")
        self.log_dict(
            {f"{k}_epoch": v for k, v in presence.compute().items()}, sync_dist=True
        )
        presence.reset()


class SMPKelpSpeciesSegmentationModel(KelpSpeciesMixin, SMPSegmentationModel):
    """SMP kelp species model with the partial-label loss (see `KelpSpeciesMixin`)."""


# Older names, kept so existing configs and checkpoints keep loading.
SMPBinarySegmentationModel = SMPSegmentationModel
SMPMulticlassSegmentationModel = SMPSegmentationModel
