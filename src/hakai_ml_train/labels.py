"""Label remapping, shared by dataset preparation and every data module."""

from typing import TypeVar

import numpy as np
import torch

Labels = TypeVar("Labels", np.ndarray, torch.Tensor)


def remap_labels(
    labels: Labels, mapping: dict[int, int], default: int | None = None
) -> Labels:
    """Return a copy of ``labels`` with each stored value mapped to a new one.

    Args:
        labels: Integer label array or tensor.
        mapping: Stored value -> new value. Every lookup reads the original
            labels, so ``{1: 2, 2: 1}`` swaps classes.
        default: Value for stored labels not in ``mapping``. ``None`` leaves
            them unchanged.
    """
    if default is None:
        out = labels.clone() if isinstance(labels, torch.Tensor) else labels.copy()
    elif isinstance(labels, torch.Tensor):
        out = torch.full_like(labels, default)
    else:
        out = np.full_like(labels, default)
    for src, dst in mapping.items():
        out[labels == src] = dst
    return out
