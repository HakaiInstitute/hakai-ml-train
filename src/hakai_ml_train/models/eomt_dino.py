from typing import Any

import torch
import torch.nn.functional as F
from huggingface_hub import PyTorchModelHubMixin
from transformers import (
    DINOv3ViTConfig,
    DINOv3ViTModel,
    EomtDinov3Config,
    EomtDinov3ForUniversalSegmentation,
)

from hakai_ml_train.models.base import SegmentationModel


def _load_dinov3_backbone_weights(
    model: EomtDinov3ForUniversalSegmentation,
    pretrained_model_name_or_path: str,
) -> None:
    """Load DINOv3ViT backbone weights into an EomtDinov3 model.

    The DINOv3ViT and EomtDinov3 have nearly identical backbone param names
    differing only by pluralization: layer.N.* -> layers.N.*, norm.* -> layernorm.*.
    """
    vit = DINOv3ViTModel.from_pretrained(pretrained_model_name_or_path)
    vit_state = vit.state_dict()

    renamed = {}
    for key, value in vit_state.items():
        if key == "embeddings.mask_token":
            continue
        new_key = key.replace("layer.", "layers.").replace("norm.", "layernorm.")
        renamed[new_key] = value

    # Filter to only keys present in the model — the pretrained ViT may use a
    # different MLP variant (e.g. SwiGLU gate_proj) not present in EomtDinov3.
    model_keys = set(model.state_dict().keys())
    filtered = {k: v for k, v in renamed.items() if k in model_keys}

    model.load_state_dict(filtered, strict=False)


def _convert_semantic_labels(
    y: torch.Tensor,
    num_classes: int,
    ignore_index: int | None = None,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Convert (B, H, W) class-index labels to EoMT format.

    Returns:
        mask_labels: list of B tensors, each (K, H, W) binary masks
        class_labels: list of B tensors, each (K,) class indices
    """
    B, H, W = y.shape
    mask_labels = []
    class_labels = []

    for i in range(B):
        yi = y[i]  # (H, W)
        masks = []
        classes = []

        for c in range(num_classes):
            mask = (yi == c).float()  # (H, W)
            if ignore_index is not None:
                mask[yi == ignore_index] = 0.0
            masks.append(mask)
            classes.append(c)

        mask_labels.append(torch.stack(masks))  # (K, H, W)
        class_labels.append(torch.tensor(classes, dtype=torch.long, device=y.device))

    return mask_labels, class_labels


def _get_semantic_probs(
    outputs,
    num_classes: int,
    target_size: tuple[int, int],
) -> torch.Tensor:
    """Post-process EoMT outputs into (B, C, H, W) semantic probability maps.

    Reproduces the EoMT post-processing: class_probs @ mask_probs -> semantic map.
    """
    # class_queries_logits: (B, Q, num_classes+1) — last class is no-object
    # masks_queries_logits: (B, Q, h, w) — low-res mask logits
    class_logits = outputs.class_queries_logits  # (B, Q, C+1)
    mask_logits = outputs.masks_queries_logits  # (B, Q, h, w)

    # Get class probabilities, excluding the no-object class
    class_probs = class_logits.softmax(dim=-1)[..., :-1]  # (B, Q, C)

    # Get mask probabilities
    mask_probs = mask_logits.sigmoid()  # (B, Q, h, w)

    # Combine: (B, Q, C) x (B, Q, h, w) -> (B, C, h, w)
    semantic = torch.einsum("bqc,bqhw->bchw", class_probs, mask_probs)

    # Interpolate to target size
    semantic = F.interpolate(
        semantic, size=target_size, mode="bilinear", align_corners=False
    )

    return semantic


class EomtDinoSegmentationModel(
    SegmentationModel,
    PyTorchModelHubMixin,
    library_name="habitat-mapper",
    tags=["pytorch", "kelp", "segmentation", "drones", "remote-sensing"],
    repo_url="https://github.com/HakaiInstitute/habitat-mapper",
    docs_url="https://habitat-mapper.readthedocs.io/",
):
    """EoMT (Encoder-only Mask Transformer) on a pretrained DINOv3 ViT.

    The loss is EoMT's own mask-classification loss, so ``loss`` is not used.
    `forward` returns per-class probabilities.

    Args:
        model_opts: Must contain ``pretrained_model_name_or_path``, a DINOv3 ViT
            on the HuggingFace Hub.
        image_size: Training image size.
        num_queries: Number of mask queries.
        **kwargs: See `SegmentationModel`.
    """

    def __init__(
        self,
        model_opts: dict[str, Any],
        image_size: int = 640,
        num_queries: int = 100,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.model = torch.compile(self.model)

    def _create_model(self) -> torch.nn.Module:
        pretrained_path = self.hparams.model_opts["pretrained_model_name_or_path"]

        # Build EomtDinov3Config from the DINOv3ViT pretrained config
        vit_config = DINOv3ViTConfig.from_pretrained(pretrained_path)
        eomt_config = EomtDinov3Config(
            hidden_size=vit_config.hidden_size,
            intermediate_size=vit_config.intermediate_size,
            num_hidden_layers=vit_config.num_hidden_layers,
            num_attention_heads=vit_config.num_attention_heads,
            patch_size=vit_config.patch_size,
            num_channels=vit_config.num_channels,
            num_register_tokens=vit_config.num_register_tokens,
            hidden_act=vit_config.hidden_act,
            layer_norm_eps=vit_config.layer_norm_eps,
            layerscale_value=vit_config.layerscale_value,
            drop_path_rate=vit_config.drop_path_rate,
            image_size=self.hparams.image_size,
            num_labels=self.hparams.num_classes,
            num_queries=self.hparams.num_queries,
        )

        # Create model with random init, then load backbone weights
        model = EomtDinov3ForUniversalSegmentation(eomt_config)
        _load_dinov3_backbone_weights(model, pretrained_path)
        return model

    def _freeze_backbone(self) -> None:
        for name, param in self.model.named_parameters():
            if name.startswith(("embeddings.", "layers.", "layernorm.")):
                param.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, H, W = x.shape
        outputs = self.model(pixel_values=x)
        return _get_semantic_probs(outputs, self.hparams.num_classes, (H, W))

    def _probs(self, outputs: torch.Tensor) -> torch.Tensor:
        return outputs  # forward() already returns probabilities

    def _step(self, x, y, phase):
        _, _, H, W = x.shape
        mask_labels, class_labels = _convert_semantic_labels(
            y, self.hparams.num_classes, self.hparams.ignore_index
        )
        outputs = self.model(
            pixel_values=x, mask_labels=mask_labels, class_labels=class_labels
        )
        probs = _get_semantic_probs(outputs, self.hparams.num_classes, (H, W))
        return {"loss": outputs.loss}, probs, y


# Older names, kept so existing configs and checkpoints keep loading.
EomtDinoBinarySegmentationModel = EomtDinoSegmentationModel
EomtDinoMulticlassSegmentationModel = EomtDinoSegmentationModel
