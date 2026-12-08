from hakai_ml_train.diff_config import diff


def pipeline(*transforms):
    return {
        "data": {"train_transforms": {"transform": {"transforms": list(transforms)}}}
    }


def test_reports_changed_added_and_removed_keys():
    a = {"model": {"lr": 1e-3, "loss": "DiceLoss"}, "seed": 1}
    b = {"model": {"lr": 3e-4, "arch": "Unet"}, "seed": 1}
    assert diff(a, b) == [
        "+ model.arch: 'Unet'",
        "- model.loss: 'DiceLoss'",
        "~ model.lr: 0.001 -> 0.0003",
    ]


def test_labels_augmentations_by_class():
    a = pipeline({"__class_fullname__": "D4", "p": 1.0})
    b = pipeline({"__class_fullname__": "D4", "p": 0.5})
    assert diff(a, b) == [
        "~ data.train_transforms.transform.transforms[0:D4].p: 1.0 -> 0.5"
    ]


def test_identical_configs_have_no_diff():
    a = pipeline({"__class_fullname__": "D4", "p": 1.0})
    assert diff(a, a) == []
