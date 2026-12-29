import json
from pathlib import Path

import cv2
import numpy as np
from samples import BOX, FAR, scene

from hydrosearch.lab.tune import (
    choose,
    count_hits,
    detect_all,
    is_test,
    label_path,
    load_clips,
    read_boxes,
    score,
)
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


SETTINGS = [{"gain_max": 2.5, "clip_limit": 2.0, "alpha": 0.1}]


def test_every_view_is_scored_and_chosen():
    photos = detect_all([([scene()], BOX[:, :4])], lambda photo: BOX, SETTINGS)
    rows = score(photos, SETTINGS, [0.3])
    assert [r["mode"] for r in rows] == ["raw", "clean", "raw+clean"]
    assert all(r["recall"] == 1 and r["false_per_frame"] == 0 for r in rows)
    assert choose(rows, "raw+clean", 0.1)["gain_max"] == 2.5


def test_a_noisy_view_gets_no_credit_for_extra_false_alarms():
    # Cleaning finds the person at 0.6, but a wrong box scores higher, at 0.7.
    photos = [(BOX[:, :4], NO_BOXES, [np.vstack([BOX, FAR])])]
    rows = score(photos, SETTINGS, [0.3, 0.65, 0.8])
    assert choose(rows, "clean", 1.0)["recall"] == 1
    fair = choose(rows, "clean", 0.0)
    assert (fair["recall"], fair["min_score"]) == (0, 0.8)


def test_no_choice_when_every_threshold_is_too_noisy():
    photos = [(BOX[:, :4], FAR, [FAR])]
    assert choose(score(photos, SETTINGS, [0.3]), "raw", 0.1) is None


def test_test_set_is_protected():
    assert is_test(Path("/x/data/ready/test")) and is_test(Path("/x/data/ready/test/a.jpg"))
    assert not is_test(Path("/x/data/ready/val"))


def test_tune_reads_the_prepared_set(tmp_path):
    val = tmp_path / "ready" / "val"
    val.mkdir(parents=True)
    cv2.imwrite(str(val / "a.jpg"), np.zeros((100, 200, 3), np.uint8))
    line = {"file": "val/a.jpg", "scene": "s", "split": "val", "boxes": [[0.4, 0.3, 0.6, 0.7]]}
    (tmp_path / "ready" / "index.jsonl").write_text(json.dumps(line) + "\n")
    clips = list(load_clips(val, False, [], 0, 0))
    assert len(clips) == 1
    assert np.allclose(clips[0][1], [[80, 30, 40, 40]])
