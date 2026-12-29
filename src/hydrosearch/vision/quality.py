"""How far can we trust this frame? A 0-1 score plus the main reason.

This measures the VIEW, not whether a person is there. The limits below were set
on simulated water, so check them again on real footage.
"""
from typing import NamedTuple

import cv2
import numpy as np

# (bad, good): at or below bad scores 0, at or above good scores 1.
CONTRAST = (5.0, 30.0)      # spread of lightness, in 0-255 units
BRIGHTNESS = (15.0, 60.0)   # average lightness
COLOUR = (0.0, 0.5)         # weakest colour / strongest colour


class Quality(NamedTuple):
    score: float
    level: str    # "high", "medium" or "low"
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

    if score >= 0.7:
        return Quality(score, "high", "clear view" if score > 0.95 else reason)
    return Quality(score, "medium" if score >= 0.35 else "low", reason)
