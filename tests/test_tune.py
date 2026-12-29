from pathlib import Path

import numpy as np
from samples import BOX, scene

from hydrosearch.lab.tune import choose, count_hits, evaluate, is_test, label_path, read_boxes
from hydrosearch.vision.detect import NO_BOXES


def test_label_path_and_boxes(tmp_path):
    assert label_path(Path("val/images/a.jpg")) == Path("val/labels/a.txt")
    assert label_path(Path("val/a.jpg")) == Path("val/a.txt")
    file = tmp_path / "a.txt"
    file.write_text("0 0.5 0.5 0.2 0.4\n1 0.1 0.1 0.1 0.1\n")
    assert np.allclose(read_boxes(file, (100, 200, 3), 0), [[80, 30, 40, 40]])


def test_two_boxes_on_one_person_is_one_hit_and_one_false_alarm():
    assert count_hits(np.vstack([BOX, BOX]), BOX[:, :4]) == (1, 1)
    assert count_hits(NO_BOXES, BOX[:, :4]) == (0, 0)


def test_evaluate_and_choose():
    settings = [{"gain_max": 2.5, "clip_limit": 2.0, "alpha": 0.1}]
    rows = evaluate([([scene()], BOX[:, :4])], lambda photo: BOX, settings)
    assert all(r["recall"] == 1 and r["false_per_frame"] == 0 for r in rows)
    assert choose(rows, 0.5)["mode"] == "raw+clean"


def test_test_set_is_protected():
    assert is_test(Path("/x/data/ready/test")) and is_test(Path("/x/data/ready/test/a.jpg"))
    assert not is_test(Path("/x/data/ready/val"))
