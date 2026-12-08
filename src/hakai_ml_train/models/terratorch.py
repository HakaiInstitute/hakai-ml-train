from typing import Any

import torch
from huggingface_hub import PyTorchModelHubMixin
from terratorch.models import EncoderDecoderFactory
from terratorch.models.backbones.dofa_vit import DOFAEncoderWrapper, load_dofa_weights
from terratorch.registry import TERRATORCH_BACKBONE_REGISTRY
from torchgeo.models import dofa
from torchvision.models._api import Weights

from hakai_ml_train.models.base import SegmentationModel
from hakai_ml_train.optim import LayerDecayMixin

model_factory = EncoderDecoderFactory()


@TERRATORCH_BACKBONE_REGISTRY.register
def dofa_base_patch16_224_custom(
    wavelengths,
    pretrained=False,
    ckpt_data: str | None = None,
    weights: Weights | None = dofa.DOFABase16_Weights.DOFA_MAE,
    out_indices: list | None = None,
    pos_interpolation_mode: str = "bilinear",
    **kwargs,
):
    model = dofa.dofa_base_patch16_224(**kwargs)
    input_size = kwargs.get("img_size", 224)
    if pretrained:
        model = load_dofa_weights(
            model, pos_interpolation_mode, ckpt_data, weights, input_size
        )

    return DOFAEncoderWrapper(model, wavelengths, weights, out_indices)


@TERRATORCH_BACKBONE_REGISTRY.register
def dofa_large_patch16_224_custom(
    wavelengths,
    pretrained=False,
    ckpt_data: str | None = None,
    weights: Weights | None = dofa.DOFALarge16_Weights.DOFA_MAE,
    out_indices: list | None = None,
    pos_interpolation_mode: str = "bilinear",
    **kwargs,
):
    model = dofa.dofa_large_patch16_224(**kwargs)
    input_size = kwargs.get("img_size", 224)
    if pretrained:
        model = load_dofa_weights(
            model, pos_interpolation_mode, ckpt_data, weights, input_size
        )

    return DOFAEncoderWrapper(model, wavelengths, weights, out_indices)


class TerraTorchSegmentationModel(
    SegmentationModel,
    PyTorchModelHubMixin,
    LayerDecayMixin,
    library_name="habitat_mapper",
    tags=["pytorch", "kelp", "segmentation", "drones", "remote-sensing"],
    repo_url="https://github.com/HakaiInstitute/habitat-mapper",
    docs_url="https://habitat-mapper.readthedocs.io/",
):
    """A TerraTorch encoder-decoder model, e.g. DOFA for multispectral imagery.

    Args:
        model_opts: Keyword arguments for TerraTorch's
            ``EncoderDecoderFactory.build_model`` (backbone, necks, decoder, ...).
        **kwargs: See `SegmentationModel`.
    """

    # DOFAEncoderWrapper holds the raw ViT at `.dofa_model`.
    backbone_module_path = "model.encoder.dofa_model"

    def __init__(self, model_opts: dict[str, Any], **kwargs):
        super().__init__(**kwargs)

    def _create_model(self) -> torch.nn.Module:
        return model_factory.build_model(
            task="segmentation",
            num_classes=self.hparams.num_classes,
            **self.hparams.model_opts,
        )

    @property
    def in_channels(self) -> int:
        wavelengths = self.hparams.model_opts.get("backbone_wavelengths")
        return len(wavelengths) if wavelengths else super().in_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x).output
