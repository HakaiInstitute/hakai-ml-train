"""Data modules. `BaseDataModule` owns everything except how a split is loaded."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import albumentations as A
import datasets as hf_datasets
import lightning.pytorch as pl
import numpy as np
import torch
from albumentations import to_dict
from torch.utils.data import DataLoader, Dataset, Sampler
from torchvision.datasets import VisionDataset

from hakai_ml_train.labels import remap_labels

SPLITS = ("train", "val", "test")
#: Splits each Lightning stage needs; ``None`` means all of them.
STAGE_SPLITS = {"fit": ("train", "val"), "validate": ("val",), "test": ("test",)}


def _apply(transforms, image, label):
    if transforms is None:
        return image, label
    with torch.no_grad():
        augmented = transforms(image=image, mask=label)
    return augmented["image"], augmented["mask"]


class NpzSegmentationDataset(VisionDataset):
    """Pre-chipped ``*.npz`` files, each holding an ``image`` (H, W, C) and ``label`` (H, W).

    ``label_remap`` maps stored label values to new ones before transforms run,
    e.g. ``{2: 1}`` merges species classes 1 and 2 into a single kelp class.
    """

    def __init__(
        self,
        root: str,
        *args,
        label_remap: dict[int, int] | None = None,
        **kwargs,
    ):
        super().__init__(root, *args, **kwargs)
        self.chips = sorted(Path(root).glob("*.npz"))
        self.label_remap = label_remap

    def __len__(self):
        return len(self.chips)

    def __getitem__(self, idx):
        data = np.load(self.chips[idx])
        image, label = data["image"], data["label"]
        if self.label_remap:
            label = remap_labels(label, self.label_remap)
        return _apply(self.transforms, image, label)


class WebDataset(Dataset):
    """Chips from a HuggingFace dataset with ``image.tif`` and ``label.tif`` columns."""

    def __init__(
        self,
        root: str,
        split: str = "train",
        transforms=None,
        label_remap: dict[int, int] | None = None,
    ):
        super().__init__()
        self.transforms = transforms
        self.label_remap = label_remap
        self._dataset = hf_datasets.load_dataset(root, split=split)

    def __len__(self):
        return len(self._dataset)

    def __getitem__(self, idx):
        sample = self._dataset[idx]
        image = np.array(sample["image.tif"])
        label = np.array(sample["label.tif"])
        if self.label_remap:
            label = remap_labels(label, self.label_remap)
        return _apply(self.transforms, image, label)


# noinspection PyAbstractClass
class BaseDataModule(pl.LightningDataModule):
    """Builds datasets per split and serves them; subclasses say how a split loads.

    Batches are ``(image, label)`` tuples. Train batches are shuffled (or drawn
    by the subclass's sampler); val and test batches are in a fixed order.

    Args:
        batch_size: Samples per batch.
        num_workers: DataLoader worker processes.
        pin_memory: Pin batches in page-locked memory.
        persistent_workers: Keep workers alive between epochs (when num_workers > 0).
        train_transforms: Serialized Albumentations pipeline (``A.to_dict``)
            for the train split.
        test_transforms: Serialized Albumentations pipeline for val and test.
        label_remap: Stored label value -> training target, applied before
            transforms. Unlisted values are unchanged.
    """

    def __init__(
        self,
        batch_size: int,
        num_workers: int = os.cpu_count() or 0,
        pin_memory: bool = True,
        persistent_workers: bool = False,
        train_transforms: Any | None = None,
        test_transforms: Any | None = None,
        label_remap: dict[int, int] | None = None,
    ):
        super().__init__()
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.persistent_workers = persistent_workers
        self.label_remap = label_remap
        self.train_trans = (
            A.from_dict(train_transforms) if train_transforms is not None else None
        )
        self.test_trans = (
            A.from_dict(test_transforms) if test_transforms is not None else None
        )

        self.datasets: dict[str, Dataset] = {}
        self.samplers: dict[str, Sampler | None] = {}

    def _make_dataset(self, split: str, transforms) -> Dataset:
        """Build the dataset for ``split`` ("train", "val" or "test")."""
        raise NotImplementedError

    def _make_sampler(self, split: str, dataset: Dataset) -> Sampler | None:
        """Optional sampler for ``split``; ``None`` uses the default ordering."""
        return None

    def setup(self, stage: str | None = None):
        for split in STAGE_SPLITS.get(stage, SPLITS):
            if split not in self.datasets:
                trans = self.train_trans if split == "train" else self.test_trans
                self.datasets[split] = self._make_dataset(split, trans)
                self.samplers[split] = self._make_sampler(split, self.datasets[split])

    def _loader(self, split: str) -> DataLoader:
        sampler = self.samplers[split]
        shuffle_train = split == "train" and sampler is None
        return DataLoader(
            self.datasets[split],
            sampler=sampler,
            shuffle=shuffle_train,
            drop_last=shuffle_train,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=self.persistent_workers and self.num_workers > 0,
        )

    def train_dataloader(self) -> DataLoader:
        return self._loader("train")

    def val_dataloader(self) -> DataLoader:
        return self._loader("val")

    def test_dataloader(self) -> DataLoader:
        return self._loader("test")

    def on_after_batch_transfer(self, batch: Any, dataloader_idx: int) -> Any:
        # Record the augmentation pipelines in the W&B run config, once.
        if not getattr(self, "_logged_transforms", False):
            logger = self.trainer.logger
            if (
                logger
                and self.train_trans
                and hasattr(logger.experiment.config, "update")
            ):
                logger.experiment.config.update(
                    {
                        "train_transforms": to_dict(self.train_trans),
                        "test_transforms": to_dict(self.test_trans),
                    },
                    allow_val_change=True,
                )
            self._logged_transforms = True
        return batch


# noinspection PyAbstractClass
class DataModule(BaseDataModule):
    """Pre-chipped NPZ datasets, one directory per split (see `prepare/make_chip_dataset`).

    Args:
        train_chip_dir, val_chip_dir, test_chip_dir: Directories of ``*.npz`` chips.
        **kwargs: See `BaseDataModule`.
    """

    def __init__(
        self, train_chip_dir: str, val_chip_dir: str, test_chip_dir: str, **kwargs
    ):
        super().__init__(**kwargs)
        self.chip_dirs = {
            "train": train_chip_dir,
            "val": val_chip_dir,
            "test": test_chip_dir,
        }

    def _make_dataset(self, split, transforms):
        return NpzSegmentationDataset(
            self.chip_dirs[split], transforms=transforms, label_remap=self.label_remap
        )


# noinspection PyAbstractClass
class WebDataModule(DataModule):
    """Chips from a HuggingFace Hub dataset; the ``*_chip_dir`` args are its repo id.

    Reads the dataset's ``train``, ``validation`` and ``test`` splits.
    """

    HF_SPLITS = {"train": "train", "val": "validation", "test": "test"}

    def _make_dataset(self, split, transforms):
        return WebDataset(
            self.chip_dirs[split],
            split=self.HF_SPLITS[split],
            transforms=transforms,
            label_remap=self.label_remap,
        )
