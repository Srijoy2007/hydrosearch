import numpy as np

from hydrosearch.lab import lake


def test_only_one_box_can_be_the_diver():
    boxes = np.array([[0, 0, 10, 10, 0.9], [2, 2, 10, 10, 0.5], [50, 50, 10, 10, 0.3]])
    rows = lake.count(boxes, np.array([5, 5]))
    assert rows[0].tolist() == [1, 2]                              # the second box is a false alarm
    assert rows[lake.THRESHOLDS.index(0.4)].tolist() == [1, 1]
    assert rows[lake.THRESHOLDS.index(0.94)].tolist() == [0, 0]


def test_no_boxes_means_nothing_found():
    assert lake.count(np.zeros((0, 5)), np.array([5, 5])).sum() == 0


def test_best_stays_within_the_false_alarm_limit():
    counts = np.array([[9, 50], [7, 1], [5, 0]])
    assert lake.best(counts, 10) == 1
    assert lake.best(np.array([[9, 50]]), 10) is None
