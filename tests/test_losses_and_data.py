import numpy as np
import pytest
import torch

from hakai_ml_train.data import NpzSegmentationDataset
from hakai_ml_train.losses import LabelSmoothingCrossEntropy, LabelSmoothingLovasz
from hakai_ml_train.transforms import get_test_transforms, get_train_transforms


@pytest.mark.parametrize("mode,channels", [("binary", 1), ("multiclass", 3)])
def test_label_smoothing_ce_ignores_ignore_index(mode, channels):
    loss_fn = LabelSmoothingCrossEntropy(mode=mode, ignore_index=-100)
    logits = torch.randn(1, channels, 4, 4)
    target = torch.randint(0, max(channels, 2), (1, 4, 4))
    target[0, 0] = -100
    if mode == "binary":
        target = target.unsqueeze(1)

    changed = logits.clone()
    changed[..., 0, :] += 100  # only the ignored row changes
    assert loss_fn(logits, target) == pytest.approx(loss_fn(changed, target).item())


def test_label_smoothing_lovasz_runs():
    loss_fn = LabelSmoothingLovasz(mode="multiclass")
    loss = loss_fn(torch.randn(2, 3, 8, 8), torch.randint(0, 3, (2, 8, 8)))
    assert torch.isfinite(loss)


def test_npz_dataset_applies_label_remap(tmp_path):
    image = np.zeros((4, 4, 3), dtype=np.uint8)
    label = np.array([[0, 1, 2, 3]] * 4)
    np.savez(tmp_path / "chip.npz", image=image, label=label)

    ds = NpzSegmentationDataset(str(tmp_path), label_remap={2: 1, 3: -100})
    _, remapped = ds[0]
    assert remapped[0].tolist() == [0, 1, 1, -100]


def test_reference_transforms_run():
    image = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
    mask = np.zeros((64, 64), dtype=np.int64)
    for transform in (get_train_transforms(), get_test_transforms()):
        out = transform(image=image, mask=mask)
        assert out["image"].shape == (3, 64, 64)
