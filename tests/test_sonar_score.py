import numpy as np
import pytest

from hydrosearch.lab.sonar_net.score import (
    average_and_worst,
    by_recording,
    compare,
    cutoff,
    score,
)

NOBODY = np.zeros((0, 4), np.float32)
PERSON = np.array([[10, 10, 40, 80]], np.float32)


def box(min_score, x=10):
    return np.array([[x, 10, 40, 80, min_score]], np.float32)


#NOTE: 200 empty
EMPTY = [("a", NOBODY, box(i / 1000)) for i in range(200)]


def test_cutoff_allows_one_false_alarm_per_100_empty_pictures():
    result = score(EMPTY, cutoff(EMPTY))
    assert result["false"] == 0.01
    assert result["found"] is None


def test_equal_scores_never_break_the_limit():
    same = [("a", NOBODY, box(0.5)) for _ in range(200)]
    assert score(same, cutoff(same))["false"] == 0


def test_pictures_without_empty_ones_give_no_false_alarm_rate():
    lake = [("lake", PERSON, box(0.9))]
    assert score(lake, 0.5)["false"] is None
    with pytest.raises(ValueError):
        cutoff(lake)


def test_every_recording_counts_the_same():
    pictures = [("a", PERSON, box(0.9))] * 3 + [("b", PERSON, box(0.9, x=200))] + EMPTY
    rows = by_recording(pictures, 0.5)
    assert rows["a"]["found"] == 1 and rows["b"]["found"] == 0
    assert average_and_worst(rows) == (0.5, 0)


def test_compare_goes_picture_by_picture():
    first = [("a", PERSON, box(0.9)), ("a", PERSON, box(0.1)), ("a", PERSON, box(0.9))]
    second = [("a", PERSON, box(0.1)), ("a", PERSON, box(0.9)), ("a", PERSON, box(0.9))]
    assert compare(first, second, 0.5, 0.5) == {"second_better": 1, "second_worse": 1}
    with pytest.raises(ValueError):
        compare(first, second[:2], 0.5, 0.5)
