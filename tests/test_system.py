from pathlib import Path

import numpy as np
import pytest

from hydrosearch.detect import NO_BOXES, decode_yolov8, decode_yolox, iou, letterbox
from hydrosearch.pipeline import Seeker, merge
from hydrosearch.quality import assess
from hydrosearch.simulate import degrade
from hydrosearch.tune import choose, count_hits, evaluate, is_test, label_path, read_boxes

BOX = np.array([[10, 10, 40, 80, 0.6]], np.float32)
FAR = np.array([[100, 10, 40, 80, 0.7]], np.float32)


def scene():
    """Large light and dark blocks, so there is real contrast to lose."""
    rng = np.random.default_rng(2)
    blocks = rng.integers(0, 256, (6, 8, 3), dtype=np.uint8)
    return blocks.repeat(20, axis=0).repeat(20, axis=1)


# --- quality ---

def test_quality_falls_with_murk():
    scores = [assess(degrade(scene(), murk=m)).score for m in (0.1, 0.4, 0.9)]
    assert scores[0] > scores[1] > scores[2]


def test_noise_is_not_mistaken_for_contrast():
    rng = np.random.default_rng(0)
    noise = np.clip(rng.normal(120, 40, (480, 640, 3)), 0, 255).astype(np.uint8)
    assert assess(noise).level == "low"


def test_black_is_too_dark():
    quality = assess(np.zeros((64, 64, 3), np.uint8))
    assert (quality.level, quality.reason) == ("low", "too dark")


# --- merging and the whole pipeline ---

def test_cleaning_cannot_remove_a_raw_detection():
    for clean in (NO_BOXES, FAR, BOX):
        assert tuple(BOX[0, :4]) in [d.box for d in merge(BOX, clean)]


def test_merge_names_the_source():
    assert [d.source for d in merge(BOX, BOX)] == ["both"]
    assert [d.source for d in merge(BOX, FAR)] == ["raw", "clean"]
    assert [d.source for d in merge(NO_BOXES, FAR)] == ["clean"]


def test_raw_detection_survives_a_broken_cleaner():
    def broken(photo):
        raise RuntimeError("broken")
    result = Seeker(lambda photo: BOX, broken)(scene())
    assert result.status == "PERSON"


def test_bad_view_is_not_reported_as_nothing_seen():
    black = np.zeros((64, 64, 3), np.uint8)
    seeker = Seeker(lambda photo: NO_BOXES)
    assert seeker(black).status == "CANNOT SEE"
    assert Seeker(lambda photo: NO_BOXES)(scene()).status == "NOTHING SEEN"


# --- detector maths ---

def test_iou():
    assert iou(BOX, BOX)[0, 0] == pytest.approx(1)
    assert iou(BOX, FAR)[0, 0] == 0


def test_letterbox():
    square, ratio = letterbox(np.zeros((100, 200, 3), np.uint8), 416)
    assert square.shape == (416, 416, 3)
    assert ratio == pytest.approx(2.08)


def test_decode_yolox_uses_grid_and_stride():
    out = np.zeros((52**2 + 26**2 + 13**2, 85), np.float32)
    row = 52 * 3 + 5  # stride 8, column 5, row 3
    out[row, :6] = [0.5, 0.5, np.log(2), np.log(4), 0.8, 0.5]
    centre, wh, scores = decode_yolox(out, 416, 0)
    assert np.allclose(centre[row], [44, 28])
    assert np.allclose(wh[row], [16, 32])
    assert scores[row] == pytest.approx(0.4)


def test_decode_yolov8():
    out = np.zeros((84, 10), np.float32)
    out[:5, 2] = [50, 60, 20, 40, 0.9]
    centre, wh, scores = decode_yolov8(out, 640, 0)
    assert np.allclose(centre[2], [50, 60]) and np.allclose(wh[2], [20, 40])
    assert scores[2] == pytest.approx(0.9)


# --- tuning ---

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
