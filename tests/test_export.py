import numpy as np
import onnxruntime as ort
import pytest
import torch
import yaml

from hakai_ml_train.deploy.export import export_onnx, export_torchscript, load_model
from hakai_ml_train.models.smp import SMPSegmentationModel

INIT_ARGS = {
    "architecture": "Unet",
    "encoder_name": "resnet18",
    "model_opts": {"encoder_weights": None, "in_channels": 3},
    "num_classes": 3,
    "loss": "DiceLoss",
    "loss_opts": {"mode": "multiclass"},
    "pt_path": "/training/machine/only.pt",  # must not be read at export time
}


@pytest.fixture
def trained(tmp_path):
    """A config + checkpoint pair, as `trainer.py fit` would leave behind."""
    torch.manual_seed(0)
    model = SMPSegmentationModel(**{**INIT_ARGS, "pt_path": None}).eval()
    config = tmp_path / "config.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "model": {
                    "class_path": "hakai_ml_train.models.smp.SMPSegmentationModel",
                    "init_args": INIT_ARGS,
                }
            }
        )
    )
    ckpt = tmp_path / "model.ckpt"
    torch.save({"state_dict": model.state_dict()}, ckpt)
    return model, config, ckpt


def test_load_model_restores_checkpoint_weights(trained):
    model, config, ckpt = trained
    loaded = load_model(config, ckpt)
    x = torch.rand(1, 3, 64, 64)
    torch.testing.assert_close(loaded(x), model(x))


@pytest.mark.parametrize("dynamo", [True, False])
def test_onnx_export_matches_torch_at_new_sizes(trained, tmp_path, dynamo):
    model, config, ckpt = trained
    out = tmp_path / "model.onnx"
    export_onnx(load_model(config, ckpt), out, dynamo=dynamo, min_image_size=32)

    session = ort.InferenceSession(str(out))
    x = torch.rand(3, 3, 96, 128)  # batch and spatial size differ from export
    (onnx_out,) = session.run(None, {session.get_inputs()[0].name: x.numpy()})
    np.testing.assert_allclose(onnx_out, model(x).detach().numpy(), atol=1e-4)


def test_torchscript_export_is_the_bare_network(trained, tmp_path):
    model, config, ckpt = trained
    out = tmp_path / "model.pt"
    export_torchscript(load_model(config, ckpt), out)

    scripted = torch.jit.load(out)
    x = torch.rand(1, 3, 64, 64)
    torch.testing.assert_close(scripted(x), model(x))
