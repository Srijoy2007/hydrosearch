"""Correct the colour and contrast of one underwater photo.

Only adjusts what the camera recorded. Nothing is generated.
Photos are OpenCV photos: height x width x 3, uint8, in BLUE, GREEN, RED order.

    python -m hydrosearch.vision.clean photo.jpg
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

BLUE, GREEN, RED = 0, 1, 2

GAIN_MIN = 0.5
GAIN_MAX = 2.5
CLIP_LIMIT = 2.0
ALPHA = 0.1          # how much of each new frame goes into the blend
CUT_THRESHOLD = 0.15  # jump in any of the 5 numbers that counts as a new scene
TILE_GRID = (8, 8)


def _rebuild(old, green, shift):
    """Lift a weak colour using green. Dark pixels in bright green areas gain most."""
    return old + shift * (1.0 - old) * green


def _apply_shifts(img, shift_blue, shift_red):
    """Return a copy of a 0-1 float photo with blue and red rebuilt."""
    out = img.copy()
    green = img[:, :, GREEN]
    out[:, :, BLUE] = _rebuild(img[:, :, BLUE], green, shift_blue)
    out[:, :, RED] = _rebuild(img[:, :, RED], green, shift_red)
    return out


def estimate(photo, gain_max=GAIN_MAX):
    """Return 5 numbers: [shift_blue, shift_red, gain_blue, gain_green, gain_red]."""
    img = photo.astype(np.float32) / 255.0

    # float64 here: adding up many float32 pixels builds up rounding error.
    blue, green, red = img.mean(axis=(0, 1), dtype=np.float64)
    shift_blue = max(0.0, green - blue)
    shift_red = max(0.0, green - red)

    # The gains must be measured on the photo as it looks AFTER the shifts.
    means = _apply_shifts(img, shift_blue, shift_red).mean(axis=(0, 1), dtype=np.float64)
    overall = means.mean()
    if overall < 1e-6:
        gains = np.ones(3)  # black photo: nothing to balance, so change nothing
    else:
        gains = np.clip(overall / np.maximum(means, 1e-6), GAIN_MIN, gain_max)

    return np.array([shift_blue, shift_red, *gains], dtype=np.float32)


def _improve_contrast(photo, clip_limit):
    """CLAHE on lightness only, so colours are not distorted."""
    lab = cv2.cvtColor(photo, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=TILE_GRID)
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])  # 0 = L, lightness
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def apply(photo, correction, clip_limit=CLIP_LIMIT):
    """Use the 5 numbers on a photo, then improve contrast. Returns a new photo."""
    shift_blue, shift_red = correction[:2]
    gains = correction[2:]

    img = photo.astype(np.float32) / 255.0
    img = _apply_shifts(img, shift_blue, shift_red)
    img = img * gains  # numpy matches the 3 gains to the 3 colours
    img = np.rint(np.clip(img, 0.0, 1.0) * 255.0).astype(np.uint8)
    return _improve_contrast(img, clip_limit)


# The 256 possible values of one colour, as 0-1 floats.
_LEVELS = np.arange(256, dtype=np.float32) / 255.0


def _to_uint8(values):
    return np.rint(np.clip(values, 0.0, 1.0) * 255.0).astype(np.uint8)


def apply_fast(photo, correction, clip_limit=CLIP_LIMIT):
    """Exactly the same result as apply(), with less work per pixel.

    New blue depends only on (old blue, green), and both have 256 possible values.
    So work out all 256 x 256 answers once, then look each pixel up. Same for red.
    """
    shift_blue, shift_red, gain_blue, gain_green, gain_red = correction
    old = _LEVELS[None, :]        # columns of the table
    green_level = _LEVELS[:, None]  # rows of the table
    table_blue = _to_uint8(_rebuild(old, green_level, shift_blue) * gain_blue).ravel()
    table_red = _to_uint8(_rebuild(old, green_level, shift_red) * gain_red).ravel()
    table_green = _to_uint8(_LEVELS * gain_green)

    blue, green, red = cv2.split(photo)
    row = green.astype(np.uint16) << 8   # green * 256 = where that row starts
    img = cv2.merge([
        table_blue.take(row | blue),
        cv2.LUT(green, table_green),
        table_red.take(row | red),
    ])
    return _improve_contrast(img, clip_limit)


class Cleaner:
    """Clean video without colour flicker. Make a new one for each video.

    reset_on_cut=False follows the spec: always move only alpha of the way.
    reset_on_cut=True jumps straight to the new numbers when the scene changes.
    """

    def __init__(self, alpha=ALPHA, gain_max=GAIN_MAX, clip_limit=CLIP_LIMIT,
                 reset_on_cut=False, cut_threshold=CUT_THRESHOLD):
        self.alpha = alpha
        self.gain_max = gain_max
        self.clip_limit = clip_limit
        self.reset_on_cut = reset_on_cut
        self.cut_threshold = cut_threshold
        self.correction = None   # the 5 blended numbers now in use
        self.was_cut = False     # did the last frame look like a new scene?
        self._last_new = None    # the last frame's own numbers, before blending

    def __call__(self, photo):
        # Every 4th pixel gives nearly the same averages for far less work.
        new = estimate(photo[::4, ::4], self.gain_max)

        # Compare frame with frame, not with the blend: the blend lags on purpose.
        self.was_cut = (self._last_new is not None and
                        bool(np.abs(new - self._last_new).max() > self.cut_threshold))
        self._last_new = new

        if self.correction is None or (self.was_cut and self.reset_on_cut):
            self.correction = new
        else:
            self.correction = (1 - self.alpha) * self.correction + self.alpha * new
        return apply_fast(photo, self.correction, self.clip_limit)


def main():
    parser = argparse.ArgumentParser(description="Clean one underwater photo")
    parser.add_argument("photo")
    args = parser.parse_args()

    photo = cv2.imread(args.photo)
    if photo is None:
        parser.error(f"cannot read photo: {args.photo}")

    out = Path("runs") / f"{Path(args.photo).stem}_clean.png"
    out.parent.mkdir(exist_ok=True)
    result = apply(photo, estimate(photo))
    if not cv2.imwrite(str(out), np.hstack([photo, result])):
        parser.error(f"cannot save: {out}")
    print(f"saved {out}  (original | cleaned)")


if __name__ == "__main__":
    main()
