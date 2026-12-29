"""One frame in, one answer out: raw detection + cleaned detection + trust score."""
import logging
from typing import NamedTuple

import numpy as np

from hydrosearch.vision.clean import Cleaner
from hydrosearch.vision.detect import iou
from hydrosearch.vision.quality import Quality, assess

logger = logging.getLogger(__name__)


class Detection(NamedTuple):
    box: tuple      # x, y, width, height
    score: float
    source: str     # "raw", "clean" or "both"


class Result(NamedTuple):
    detections: list
    quality: Quality
    cleaned: np.ndarray
    status: str     # "PERSON", "NOTHING SEEN" or "CANNOT SEE"


def merge(raw, clean, same=0.5):
    """Combine both sets of boxes.

    Every raw box is always kept. Cleaning can add a person or raise a score, but
    there is no way for it to remove a person found in the raw photo.
    """
    found = [Detection(tuple(b[:4].tolist()), float(b[4]), "raw") for b in raw]
    if len(clean) == 0:
        return found
    overlap = iou(clean, raw)   # one row per clean box, one column per raw box
    for box, row in zip(clean, overlap):
        if len(row) and row.max() >= same:
            i = int(row.argmax())
            found[i] = found[i]._replace(
                score=max(found[i].score, float(box[4])), source="both")
        else:
            found.append(Detection(tuple(box[:4].tolist()), float(box[4]), "clean"))
    return found


class Seeker:
    """The whole system for one video. Make a new one for each video."""

    def __init__(self, detector, cleaner=None):
        self.detector = detector
        self.cleaner = cleaner or Cleaner()

    def __call__(self, photo):
        raw = self.detector(photo)     # first, so nothing below can affect it
        quality = assess(photo)
        try:
            cleaned = self.cleaner(photo)
            clean = self.detector(cleaned)
        except Exception:
            # A fault in the extra path must not cost us the raw detections.
            logger.exception("cleaned path failed; using raw detections only")
            cleaned, clean = photo, []
        detections = merge(raw, clean)

        if detections:
            status = "PERSON"
        elif quality.level == "low":
            status = "CANNOT SEE"      # very different from "nobody is there"
        else:
            status = "NOTHING SEEN"
        return Result(detections, quality, cleaned, status)
