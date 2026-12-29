"""Is this frame too dark or too murky to look at? A 0-1 score plus the main reason.

"poor" is a warning. "usable" is NOT a promise that people will be found: on real photos the
detector misses many people in good-looking views, and this score can't tell which ones
(docs/results.md). The limits below were set on simulated water.
"""
from typing import NamedTuple

import cv2
import numpy as np

# (bad, good): at or below bad scores 0, at or above good scores 1.
CONTRAST = (5.0, 30.0)      # spread of lightness, in 0-255 units
BRIGHTNESS = (15.0, 60.0)   # average lightness
COLOUR = (0.0, 0.5)         # weakest colour / strongest colour
POOR = 0.35                 # a score below this is a poor view


class Quality(NamedTuple):
    score: float
    level: str    # "usable" or "poor"
    reason: str   # what limits the view most


def _scale(value, limits):
    bad, good = limits
    return float(np.clip((value - bad) / (good - bad), 0.0, 1.0))


def assess(photo):
    """Always pass the RAW photo: cleaning would hide the problems."""
    # Shrinking averages away noise, which would otherwise count as contrast.
    small = cv2.resize(photo, (64, 48), interpolation=cv2.INTER_AREA)
    grey = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    means = small.mean(axis=(0, 1))

    parts = {
        "low contrast, murky or empty water": _scale(grey.std(), CONTRAST),
        "too dark": _scale(grey.mean(), BRIGHTNESS),
        # Losing colour is less serious than losing shape, so it never scores below 0.5.
        "colour lost": 0.5 + 0.5 * _scale(means.min() / max(means.max(), 1e-6), COLOUR),
    }
    if parts["too dark"] < 0.5:
        reason = "too dark"  # a dark photo also has low contrast; name the cause
    else:
        reason = min(parts, key=parts.get)
    score = min(parts.values())   # one bad thing is enough to spoil the view
    return Quality(score, "poor" if score < POOR else "usable", reason)
