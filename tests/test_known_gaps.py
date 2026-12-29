"""Known bugs, written as tests. Fixing one makes its test fail until the xfail mark is removed."""
import json

import cv2
import numpy as np
import pytest

from hydrosearch.lab.tune import load_clips
from hydrosearch.live.pipeline import merge


@pytest.mark.xfail(strict=True, reason="plan step 1: tune cannot read index.jsonl")
def test_tune_reads_the_prepared_set(tmp_path):
    val = tmp_path / "ready" / "val"
    val.mkdir(parents=True)
    cv2.imwrite(str(val / "a.jpg"), np.zeros((100, 200, 3), np.uint8))
    line = {"file": "val/a.jpg", "scene": "s", "split": "val", "boxes": [[0.4, 0.3, 0.6, 0.7]]}
    (tmp_path / "ready" / "index.jsonl").write_text(json.dumps(line) + "\n")
    clips = list(load_clips(val, False, [], 0, 0))
    assert len(clips) == 1
    assert np.allclose(clips[0][1], [[80, 30, 40, 40]])


@pytest.mark.xfail(strict=True, reason="plan step 2: merge drops one of two overlapping people")
def test_two_overlapping_people_are_both_kept():
    raw = np.array([[0, 0, 100, 200, 0.6]], np.float32)
    clean = np.array([[0, 0, 100, 200, 0.7], [30, 0, 100, 200, 0.65]], np.float32)
    assert len(merge(raw, clean)) == 2
