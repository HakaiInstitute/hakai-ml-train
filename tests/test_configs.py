"""Every config in configs/ must point at code that exists.

Checks only what can be verified without data or pretrained weights: every
`class_path` and dotted class string imports, every loss name exists, and every
serialized Albumentations pipeline loads.
"""

import importlib
from pathlib import Path

import albumentations as A
import pytest
import yaml

from hakai_ml_train import losses

CONFIG_DIR = Path(__file__).parents[1] / "configs"
CONFIGS = sorted(CONFIG_DIR.rglob("*.yaml"))
DOTTED_KEYS = ("class_path", "optimizer_class", "lr_scheduler_class")


def _walk(node, key=None):
    """Yield (key, value) for every mapping entry in a nested YAML document."""
    if isinstance(node, dict):
        for k, v in node.items():
            yield k, v
            yield from _walk(v, k)
    elif isinstance(node, list):
        for item in node:
            yield from _walk(item, key)


def _import(dotted: str):
    module_path, _, name = dotted.rpartition(".")
    try:
        module = importlib.import_module(module_path)
    except ImportError as e:
        if e.name and not module_path.startswith(e.name):
            pytest.xfail(f"{module_path} failed to import a dependency: {e}")
        raise
    return getattr(module, name)


@pytest.fixture(params=CONFIGS, ids=lambda p: str(p.relative_to(CONFIG_DIR)))
def config(request):
    with open(request.param) as f:
        return yaml.safe_load(f)


def test_configs_found():
    assert len(CONFIGS) > 10


def test_dotted_paths_import(config):
    for key, value in _walk(config):
        if key in DOTTED_KEYS and isinstance(value, str):
            assert _import(value) is not None, value


def test_loss_names_exist(config):
    for key, value in _walk(config):
        if key == "loss" and isinstance(value, str):
            assert value in losses.__all__, value


def test_transforms_load(config):
    data_args = config.get("data", {}).get("init_args", {})
    for key in ("train_transforms", "test_transforms"):
        if data_args.get(key) is not None:
            assert isinstance(A.from_dict(data_args[key]), A.BaseCompose)
