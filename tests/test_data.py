import numpy as np
import pytest
import rasterio
import torch
from albumentations import Compose, ToTensorV2, to_dict
from rasterio.transform import from_origin

from hakai_ml_train.data import DataModule
from hakai_ml_train.labels import remap_labels
from hakai_ml_train.scene_data import SceneDataModule

TO_TENSOR = to_dict(Compose([ToTensorV2()]))


@pytest.mark.parametrize("as_tensor", [False, True])
def test_remap_labels_leaves_unlisted_values(as_tensor):
    labels = np.array([0, 1, 2, 3])
    labels = torch.from_numpy(labels) if as_tensor else labels
    out = remap_labels(labels, {1: 2, 2: 1})
    assert list(out) == [0, 2, 1, 3]
    assert list(labels) == [0, 1, 2, 3]  # input untouched


def test_remap_labels_with_default_matches_chip_cli_semantics():
    """`make_chip_dataset --remap 0 -100 1 2`: position = old value, rest ignored."""
    labels = torch.tensor([0, 1, 2, 3, 4, -5])
    out = remap_labels(labels, dict(enumerate([0, -100, 1, 2])), default=-100)
    assert out.tolist() == [0, -100, 1, 2, -100, -100]


def _write_chips(root, n=4):
    for split in ("train", "val", "test"):
        (root / split).mkdir()
        for i in range(n):
            image = np.full((32, 32, 3), i, dtype=np.uint8)
            label = np.full((32, 32), 2, dtype=np.int64)
            np.savez(root / split / f"chip_{i}.npz", image=image, label=label)


def test_chip_datamodule_serves_remapped_batches(tmp_path):
    _write_chips(tmp_path)
    dm = DataModule(
        train_chip_dir=str(tmp_path / "train"),
        val_chip_dir=str(tmp_path / "val"),
        test_chip_dir=str(tmp_path / "test"),
        batch_size=2,
        num_workers=0,
        persistent_workers=True,  # ignored without workers rather than erroring
        train_transforms=TO_TENSOR,
        test_transforms=TO_TENSOR,
        label_remap={2: 1},
    )
    dm.setup("fit")
    assert set(dm.datasets) == {"train", "val"}
    image, label = next(iter(dm.train_dataloader()))
    assert image.shape == (2, 3, 32, 32)
    assert (label == 1).all()
    assert len(dm.val_dataloader()) == 2

    dm.setup("test")
    assert len(dm.test_dataloader()) == 2


def _write_scene(root, split, name, value):
    for kind in ("images", "labels"):
        (root / split / kind).mkdir(parents=True, exist_ok=True)
    profile = {
        "driver": "GTiff",
        "width": 128,
        "height": 128,
        "crs": "EPSG:32609",
        "transform": from_origin(500_000, 5_600_000, 0.1, 0.1),
    }
    with rasterio.open(
        root / split / "images" / f"{name}_20240101.tif",
        "w",
        count=3,
        dtype="uint8",
        **profile,
    ) as dst:
        dst.write(np.full((3, 128, 128), 100, dtype=np.uint8))
    label = np.zeros((1, 128, 128), dtype=np.uint8)
    label[:, :64] = value
    with rasterio.open(
        root / split / "labels" / f"{name}_20240101.tif",
        "w",
        count=1,
        dtype="uint8",
        **profile,
    ) as dst:
        dst.write(label)


def test_scene_datamodule_samples_patches(tmp_path):
    for split in ("train", "val", "test"):
        _write_scene(tmp_path, split, "site", value=3)
    dm = SceneDataModule(
        root=str(tmp_path),
        batch_size=2,
        num_workers=0,
        patch_size=32,
        eval_patch_size=64,
        train_samples_per_epoch=6,
        foreground_patch_fraction=0.5,
        label_remap={3: 1},
        train_transforms=TO_TENSOR,
        test_transforms=TO_TENSOR,
    )
    dm.setup("fit")
    train = list(dm.train_dataloader())
    assert sum(len(x) for x, _ in train) == 6
    assert train[0][0].shape[1:] == (3, 32, 32)

    val_labels = torch.cat([y.flatten() for _, y in dm.val_dataloader()])
    assert len(dm.val_dataloader().sampler) == 4  # 2x2 grid of 64 px patches
    assert set(val_labels.unique().tolist()) == {0, 1}
