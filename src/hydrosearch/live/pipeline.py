"""One frame in, one answer out: raw detection + cleaned detection + trust score."""
import logging
from typing import NamedTuple

import numpy as np

from hydrosearch.vision.clean import Cleaner
from hydrosearch.vision.detect import NO_BOXES, iou
from hydrosearch.vision.quality import Quality, assess

logger = logging.getLogger(__name__)

# The warning is part of the status, so no screen or log can show one without the other.
PERSON = "PERSON"
NOTHING_SEEN = "NOTHING SEEN: people may be missed"
CANNOT_SEE = "CANNOT SEE: people may be missed"


class Detection(NamedTuple):
    box: tuple      # x, y, width, height
    score: float
    source: str     # "raw", "clean" or "both"


class Result(NamedTuple):
    detections: list
    quality: Quality
    cleaned: np.ndarray
    status: str     # PERSON, NOTHING_SEEN or CANNOT_SEE


def merge(raw, clean, same=0.5):
    """Combine both sets of boxes.

    Every raw box is always kept. Cleaning can add a person or raise a score, but
    there is no way for it to remove a person found in the raw photo.

    Each raw box pairs with one cleaned box at most, so two people who overlap stay two.
    """
    found = [Detection(tuple(b[:4].tolist()), float(b[4]), "raw") for b in raw]
    overlap = iou(clean, raw)   # one row per clean box, one column per raw box
    pairs = [(overlap[c, r], c, r) for c in range(len(clean)) for r in range(len(raw))
             if overlap[c, r] >= same]
    paired_clean, paired_raw = set(), set()
    for _, c, r in sorted(pairs, reverse=True):   # closest match first
        if c in paired_clean or r in paired_raw:
            continue
        paired_clean.add(c)
        paired_raw.add(r)
        found[r] = found[r]._replace(score=max(found[r].score, float(clean[c][4])),
                                     source="both")
    for c, box in enumerate(clean):
        if c not in paired_clean:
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
            cleaned, clean = photo, NO_BOXES
        detections = merge(raw, clean)

        if detections:
            status = PERSON
        elif quality.level == "poor":
            status = CANNOT_SEE
        else:
            status = NOTHING_SEEN
        return Result(detections, quality, cleaned, status)
