"""Export a trained checkpoint to ONNX or TorchScript.

Usage:
    python -m hakai_ml_train.deploy.export <config.yaml> <checkpoint.ckpt> <out.onnx>
    python -m hakai_ml_train.deploy.export <config.yaml> <checkpoint.ckpt> <out.pt>

The format follows the output suffix (``.onnx`` or ``.pt``) unless ``--format``
is given. ONNX exports the model's ``forward`` (logits for most models,
probabilities for EoMT); TorchScript scripts the bare network.
"""

import argparse
import importlib
from pathlib import Path

import torch
import yaml
from torch import nn
from torch.export import Dim

from hakai_ml_train.models.base import SegmentationModel

#: Init args that point at training-time weight files; the checkpoint replaces them.
_WEIGHT_PATH_ARGS = ("ckpt_path", "pt_path")


def load_model(config_path: Path, ckpt_path: Path) -> SegmentationModel:
    """Build the model a training config describes and load checkpoint weights into it."""
    with open(config_path) as f:
        model_config = yaml.safe_load(f)["model"]
    module_name, class_name = model_config["class_path"].rsplit(".", 1)
    model_class = getattr(importlib.import_module(module_name), class_name)
    init_args = {
        k: v
        for k, v in model_config.get("init_args", {}).items()
        if k not in _WEIGHT_PATH_ARGS
    }
    model = model_class(**init_args)

    checkpoint = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(checkpoint["state_dict"])

    # torch.export (used by the ONNX exporter) conflicts with compiled graphs.
    for name, submodule in list(model.named_children()):
        if hasattr(submodule, "_orig_mod"):
            setattr(model, name, submodule._orig_mod)
    return model.eval()


class _Forward(nn.Module):
    """Exposes only ``forward``, so the exporter sees a plain module."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model(x)


def export_onnx(
    model: SegmentationModel,
    output_path: Path,
    dynamic_spatial: bool = True,
    dynamo: bool = True,
    min_image_size: int = 1,
) -> None:
    """Export ``model.forward`` with a dynamic batch (and optionally spatial) size."""
    x = model.example_input()
    if dynamo:
        spatial = (
            (Dim("height", min=min_image_size), Dim("width", min=min_image_size))
            if dynamic_spatial
            else (Dim.STATIC, Dim.STATIC)
        )
        shape = (Dim("batch", min=1), Dim.STATIC, *spatial)
        extra_kwargs = {"dynamic_shapes": {"x": shape}, "dynamo": True}
    else:
        axes = {0: "batch_size"}
        if dynamic_spatial:
            axes |= {2: "height", 3: "width"}
        extra_kwargs = {
            "do_constant_folding": True,
            "dynamic_axes": {"input": axes, "output": axes},
            "dynamo": False,
        }

    with torch.no_grad():
        torch.onnx.export(
            _Forward(model).eval(),
            (x,),
            output_path,
            export_params=True,
            input_names=["input"],
            output_names=["output"],
            verbose=False,
            **extra_kwargs,
        )


def export_torchscript(model: SegmentationModel, output_path: Path) -> None:
    """Script the bare network (``model.model``), without the Lightning wrapper."""
    torch.jit.save(torch.jit.script(model.model), output_path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export a trained checkpoint to ONNX or TorchScript."
    )
    parser.add_argument("config_path", type=Path, help="Training config YAML")
    parser.add_argument("ckpt_path", type=Path, help="Lightning checkpoint")
    parser.add_argument("output_path", type=Path, help="Output .onnx or .pt file")
    parser.add_argument(
        "--format",
        choices=["onnx", "torchscript"],
        help="Default: from the output suffix (.onnx -> onnx, otherwise torchscript)",
    )
    parser.add_argument(
        "--no-dynamic-spatial",
        action="store_true",
        help="ONNX: fix height and width to the example input size",
    )
    parser.add_argument(
        "--no-dynamo",
        action="store_true",
        help="ONNX: use the TorchScript-based exporter instead of Dynamo",
    )
    parser.add_argument(
        "--min-image-size",
        type=int,
        default=1,
        help="ONNX: minimum height/width for dynamic spatial dims (default: 1)",
    )
    args = parser.parse_args()

    fmt = args.format or (
        "onnx" if args.output_path.suffix == ".onnx" else "torchscript"
    )
    model = load_model(args.config_path, args.ckpt_path)
    if fmt == "onnx":
        export_onnx(
            model,
            args.output_path,
            dynamic_spatial=not args.no_dynamic_spatial,
            dynamo=not args.no_dynamo,
            min_image_size=args.min_image_size,
        )
    else:
        export_torchscript(model, args.output_path)
    print(f"{fmt} model saved to: {args.output_path}")


if __name__ == "__main__":
    main()
