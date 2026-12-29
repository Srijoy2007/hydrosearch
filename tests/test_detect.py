import numpy as np
import pytest
from samples import BOX, FAR

from hydrosearch.vision.detect import decode_yolov8, decode_yolox, iou, letterbox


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
