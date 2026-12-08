"""Show what one experiment config changes relative to another.

Usage:
    python -m hakai_ml_train.diff_config configs/kelp-rgb/segformer_b3.yaml configs/kelp-rgb/upernet_mit_b3.yaml

Compares the parsed YAML (anchors resolved), so formatting and comments are
ignored. Augmentations in a pipeline are labelled by class name, e.g.
``transforms[3:GaussNoise].p``.
"""

import argparse
from pathlib import Path
from typing import Any

import yaml

_MISSING = object()


def flatten(node: Any, prefix: str = "") -> dict[str, Any]:
    """Map every leaf of a nested config to a dotted path."""
    if isinstance(node, dict) and node:
        out = {}
        for key, value in node.items():
            out |= flatten(value, f"{prefix}.{key}" if prefix else str(key))
        return out
    if isinstance(node, list) and node:
        out = {}
        for i, value in enumerate(node):
            label = f"{i}:{value['__class_fullname__']}" if _is_transform(value) else i
            out |= flatten(value, f"{prefix}[{label}]")
        return out
    return {prefix: node}


def _is_transform(value: Any) -> bool:
    return isinstance(value, dict) and "__class_fullname__" in value


def diff(a: dict, b: dict) -> list[str]:
    """Lines describing how config ``b`` differs from ``a``."""
    flat_a, flat_b = flatten(a), flatten(b)
    lines = []
    for key in sorted(flat_a.keys() | flat_b.keys()):
        va, vb = flat_a.get(key, _MISSING), flat_b.get(key, _MISSING)
        if va is _MISSING:
            lines.append(f"+ {key}: {vb!r}")
        elif vb is _MISSING:
            lines.append(f"- {key}: {va!r}")
        elif va != vb:
            lines.append(f"~ {key}: {va!r} -> {vb!r}")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Show what config B changes relative to config A."
    )
    parser.add_argument("a", type=Path)
    parser.add_argument("b", type=Path)
    args = parser.parse_args()
    with open(args.a) as fa, open(args.b) as fb:
        lines = diff(yaml.safe_load(fa), yaml.safe_load(fb))
    print("\n".join(lines) if lines else "No differences.")


if __name__ == "__main__":
    main()
