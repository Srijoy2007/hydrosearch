import numpy as np
import pytest

torch = pytest.importorskip("torch")

from hydrosearch.lab.sonar_net import checker, follow_score, pictures, spots
from hydrosearch.vision import reader


def test_the_bright_spot_is_found_and_cut_with_its_shadow_below():
    echo, valid = np.zeros(reader.GRID, np.float32), np.ones(reader.GRID, np.float32)
    echo[200:208, 600:608] = 6
    echo[215:240, 606:630] = -3
    found = spots.find(echo, valid)
    assert np.hypot(found[0, 0] - 603.5, found[0, 1] - 203.5) < 3
    piece = spots.cut(echo, valid, *found[0, :2]).astype(int)
    assert piece[spots.BEFORE, spots.COLUMNS // 2] > 60
    assert piece[spots.BEFORE + 12:spots.BEFORE + 24, 24:40].mean() < -15


def test_the_label_is_kept_apart_from_the_spots(library):
    crops, both, far, given = spots.prepare(pictures.load("train")[0])
    assert len(crops) == len(both) == len(far) == len(given)
    assert given.sum() == 1 and given[-1] and far[-1] == 0


def test_every_method_gets_the_same_false_alarms():
    made = {"given": np.zeros(40, bool), "person": np.ones(20, bool),
            "owner": np.repeat(np.arange(20), 2), "far": np.tile([0.1, 5.0], 20),
            "recording": np.arange(20)}
    good = np.tile([2.0, 1.0], 20)
    assert checker.rate(made, good) == {"found": 1, "top": 1}
    assert checker.rate(made, -good) == {"found": 0, "top": 0}


def test_the_checker_learns_a_simple_shape():
    rng, count = np.random.default_rng(0), 200
    crops = rng.normal(0, 5, (count, spots.ROWS, spots.COLUMNS))
    crops[:100, 20:28, 28:36] += 80
    made = {"crops": crops.astype(np.int8), "spots": np.zeros((count, 3), np.float32),
            "far": np.where(np.arange(count) < 100, 0, 9.0), "given": np.zeros(count, bool),
            "owner": np.arange(count), "recording": np.array(["a", "b"] * 100),
            "source": np.array(["uatd"] * count)}
    scores = checker.judge(checker.fit(made, "cpu", steps=15), made, "cpu")
    assert scores[:100].mean() > scores[100:].mean()


def test_hidden_people_set_the_limit():
    seen = [(5.0, True, 1.0)] * 8 + [(0.5, True, 6.0), (7.0, False, 0.0)]
    found, false, rows = follow_score.summary(seen, np.array(["a"] * 5 + ["b"] * 5), 0.1)
    assert (found, false) == (0.8, 0.1) and rows == {"a": 1.0, "b": 0.6}
