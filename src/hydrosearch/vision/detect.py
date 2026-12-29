"""Find people in one photo.

Every detector here is called the same way:
    boxes = detector(photo)   ->  float array, one row per person:
                                  [x, y, width, height, score]
so the rest of the system does not care which one is used.
"""
from pathlib import Path

import cv2
import numpy as np

NO_BOXES = np.zeros((0, 5), dtype=np.float32)


class HogDetector:
    """Built into OpenCV, no download. Trained on people STANDING on land, so it is
    only for checking that the system runs. Do not rely on it for rescue."""

    def __init__(self, min_score=0.3):
        self.min_score = min_score
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    def __call__(self, photo):
        if photo.shape[0] < 128 or photo.shape[1] < 64:
            return NO_BOXES   # smaller than the window HOG searches with
        boxes, scores = self.hog.detectMultiScale(photo, winStride=(8, 8), scale=1.05)
        if len(boxes) == 0:
            return NO_BOXES
        found = np.column_stack([boxes, np.ravel(scores)]).astype(np.float32)
        return found[found[:, 4] >= self.min_score]


def letterbox(photo, size):
    """Shrink to fit a size x size square, padding with grey. Returns square, ratio."""
    h, w = photo.shape[:2]
    ratio = min(size / h, size / w)
    new_w, new_h = max(1, round(w * ratio)), max(1, round(h * ratio))
    square = np.full((size, size, 3), 114, np.uint8)
    square[:new_h, :new_w] = cv2.resize(photo, (new_w, new_h))
    return square, ratio


def decode_yolox(out, size, person_class):
    """YOLOX rows: x, y, w, h, objectness, class scores. x, y, w, h are relative to a
    grid cell, so first work out which cell each row belongs to."""
    cells, strides = [], []
    for stride in (8, 16, 32):
        n = size // stride
        ys, xs = np.mgrid[:n, :n]
        cells.append(np.stack([xs.ravel(), ys.ravel()], axis=1))
        strides.append(np.full((n * n, 1), stride))
    cells, strides = np.concatenate(cells), np.concatenate(strides)
    centre = (out[:, :2] + cells) * strides
    wh = np.exp(np.minimum(out[:, 2:4], 10)) * strides
    return centre, wh, out[:, 4] * out[:, 5 + person_class]


def decode_yolov8(out, size, person_class):
    """YOLOv8/11 columns: x, y, w, h, class scores, already in pixels."""
    out = out.T
    return out[:, :2], out[:, 2:4], out[:, 4 + person_class]


class YoloDetector:
    """A YOLO model saved as .onnx, run by OpenCV. kind is "yolox" or "yolov8"
    (use "yolov8" for YOLO11 too)."""

    def __init__(self, path, kind="yolox", size=416, min_score=0.3, person_class=0):
        if kind not in ("yolox", "yolov8"):
            raise ValueError(f"unknown model kind: {kind}")
        if not Path(path).is_file():
            raise FileNotFoundError(f"model not found: {path}")
        self.net = cv2.dnn.readNetFromONNX(str(path))
        self.kind, self.size = kind, size
        self.min_score, self.person_class = min_score, person_class

    def __call__(self, photo):
        square, ratio = letterbox(photo, self.size)
        if self.kind == "yolox":   # trained on 0-255, blue-green-red
            blob = cv2.dnn.blobFromImage(square)
            decode = decode_yolox
        else:                      # trained on 0-1, red-green-blue
            blob = cv2.dnn.blobFromImage(square, 1 / 255.0, swapRB=True)
            decode = decode_yolov8
        self.net.setInput(blob)
        out = self.net.forward()[0]
        centre, wh, scores = decode(out, self.size, self.person_class)

        keep = scores >= self.min_score
        if not keep.any():
            return NO_BOXES
        centre, wh, scores = centre[keep] / ratio, wh[keep] / ratio, scores[keep]
        found = np.column_stack([centre - wh / 2, wh, scores]).astype(np.float32)
        # The model fires many times per person. Keep only the best of each pile.
        best = cv2.dnn.NMSBoxes(found[:, :4].tolist(), found[:, 4].tolist(),
                                self.min_score, 0.5)
        return found[np.ravel(best).astype(int)]


def iou(a, b):
    """Overlap of every box in a with every box in b: 0 = apart, 1 = identical."""
    a, b = np.asarray(a)[:, None, :4], np.asarray(b)[None, :, :4]
    top_left = np.maximum(a[..., :2], b[..., :2])
    bottom_right = np.minimum(a[..., :2] + a[..., 2:], b[..., :2] + b[..., 2:])
    shared = np.clip(bottom_right - top_left, 0, None).prod(axis=-1)
    total = a[..., 2:].prod(axis=-1) + b[..., 2:].prod(axis=-1) - shared
    return shared / np.maximum(total, 1e-6)


def add_detector_options(parser):
    parser.add_argument("--model", help=".onnx file; without it, basic HOG is used")
    parser.add_argument("--kind", choices=["yolox", "yolov8"], default="yolox")
    parser.add_argument("--size", type=int, default=416, help="model input size")
    parser.add_argument("--min-score", type=float, default=0.3)
    parser.add_argument("--person-class", type=int, default=0)


def make_detector(args):
    if args.model:
        return YoloDetector(args.model, args.kind, args.size,
                            args.min_score, args.person_class)
    print("WARNING: no --model given. Using HOG, which only suits a quick test.")
    return HogDetector(args.min_score)
