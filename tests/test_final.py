import numpy as np
import pytest

from hydrosearch.lab.final import average_precision, right_boxes

PERSON = np.array([[10, 10, 40, 80]], np.float32)


def test_a_second_box_on_the_same_person_is_wrong():
    boxes = np.array([[12, 10, 40, 80, 0.6], [10, 10, 40, 80, 0.9], [200, 10, 40, 80, 0.7]])
    rows = right_boxes(boxes, PERSON)
    assert rows[:, 0].tolist() == [0.9, 0.7, 0.6]
    assert rows[:, 1].tolist() == [1, 0, 0]


def test_boxes_on_an_empty_photo_are_all_wrong():
    rows = right_boxes(np.array([[10, 10, 40, 80, 0.9]]), np.zeros((0, 4)))
    assert rows[:, 1].tolist() == [0]
    assert right_boxes(np.zeros((0, 5)), PERSON).shape == (0, 2)


def test_average_precision():
    assert average_precision(np.array([[0.9, 1], [0.8, 1]]), 2) == 1.0
    assert average_precision(np.array([[0.9, 1]]), 2) == 0.5            # one person never found
    # Right, wrong, right: half the people at precision 1, the other half at 2/3.
    rows = np.array([[0.7, 1], [0.9, 1], [0.8, 0]])
    assert average_precision(rows, 2) == pytest.approx(0.5 + 0.5 * 2 / 3)
    assert average_precision(np.zeros((0, 2)), 2) == 0.0
