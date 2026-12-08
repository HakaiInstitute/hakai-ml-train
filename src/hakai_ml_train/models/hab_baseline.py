"""Score published habitat-mapper models with the same metrics as trained ones."""

import habitat_mapper as hab
import torch
from habitat_mapper.model import LegacyKelpRGBIModel, LegacyKelpRGBModel

from hakai_ml_train.models.base import SegmentationModel


class HabitatMapperSegmentationModel(SegmentationModel):
    """Scores a deployed Habitat-Mapper model; run with `validate` or `test` only.

    Args:
        model: Habitat-Mapper model name.
        revision: Model revision.
        outputs_probabilities: The model's ONNX graph already ends in a
            softmax/sigmoid (e.g. ``mussel-rgb@20250711``). Configure the loss
            with ``from_logits: false``.
        **kwargs: See `SegmentationModel`.
    """

    def __init__(
        self, model: str, revision: str, outputs_probabilities: bool = False, **kwargs
    ):
        super().__init__(**kwargs)

    def _create_model(self) -> torch.nn.Module:
        return hab.model_registry[self.hparams.model, self.hparams.revision]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tensor(self.model._predict(x.cpu().numpy()), device=self.device)

    def _probs(self, outputs: torch.Tensor) -> torch.Tensor:
        if self.hparams.outputs_probabilities:
            return outputs.squeeze(1) if self.is_binary else outputs
        return super()._probs(outputs)


class HabitatMapperLegacyKelpModel(HabitatMapperSegmentationModel):
    """Baseline wrapper for habitat_mapper's legacy two-network kelp models.

    `kelp-rgb` and `kelp-rgbi` don't emit one logit per class: the leading
    channel(s) score kelp presence and the trailing two score species, from two
    separately trained networks. Softmaxing all of them together -- as the
    generic wrapper does -- mixes the two heads and gives meaningless
    probabilities, so recombine them the way habitat_mapper does at inference
    time (see `habitat_mapper.model.Legacy*Model._postprocess`):

        P(bg)      = 1 - P(kelp)
        P(species) = P(kelp) * P(species | kelp)

    `forward` therefore returns probabilities rather than logits; configure the
    loss with `from_logits: false`.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        if not isinstance(self.model, (LegacyKelpRGBModel, LegacyKelpRGBIModel)):
            raise TypeError(
                f"{type(self).__name__} only handles habitat_mapper's legacy "
                f"two-network kelp models, but "
                f"{self.hparams.model}@{self.hparams.revision} loads as "
                f"{type(self.model).__name__}. Use "
                f"{HabitatMapperSegmentationModel.__name__} instead."
            )

        # The datamodule's Albumentations pipeline already scales and normalizes
        # the chips, so habitat_mapper must not do it a second time. Its default
        # max_pixel_value of "auto" also fails outright on float input, since it
        # infers the scale with np.iinfo(dtype).
        self.model.cfg.normalization = None
        self.model.cfg.max_pixel_value = 1.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = super().forward(x)

        if isinstance(self.model, LegacyKelpRGBModel):
            # Channel 0 is a lone kelp-presence logit, scored with a sigmoid.
            p_kelp = torch.sigmoid(out[:, :1])
        else:
            # Channels 0-1 are (bg, kelp) presence logits, scored with a softmax.
            p_kelp = torch.softmax(out[:, :2], dim=1)[:, 1:]

        p_species = torch.softmax(out[:, -2:], dim=1)
        return torch.cat([1 - p_kelp, p_kelp * p_species], dim=1)

    def _probs(self, outputs: torch.Tensor) -> torch.Tensor:
        return outputs  # forward() already returns probabilities
