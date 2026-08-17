import importlib.util
from pathlib import Path

import numpy as np


MODULE_PATH = Path(__file__).parents[1] / "evaluate_metrics.py"
SPEC = importlib.util.spec_from_file_location("evaluate_metrics", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_perfect_confusion_has_unit_scores():
    confusion = np.eye(MODULE.NUM_CLASSES, dtype=np.int64) * 10
    overall, per_class = MODULE.calculate_metrics(confusion)

    assert overall["pixel_accuracy"] == 1.0
    assert overall["miou"] == 1.0
    assert np.allclose(per_class["iou"], 1.0)


def test_val_split_selects_last_twenty_samples(tmp_path):
    image_dir = tmp_path / "training" / "image_2"
    label_dir = tmp_path / "training" / "semantic"
    image_dir.mkdir(parents=True)
    label_dir.mkdir(parents=True)

    for index in range(200):
        (image_dir / f"{index:06d}.png").touch()
        (label_dir / f"{index:06d}.png").touch()

    pairs = MODULE.get_file_pairs(tmp_path, "val")

    assert len(pairs) == 20
    assert pairs[0][0].stem == "000180"
    assert pairs[-1][0].stem == "000199"
