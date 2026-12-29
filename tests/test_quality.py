import numpy as np
from samples import scene

from hydrosearch.vision.quality import assess
from hydrosearch.vision.simulate import degrade


def test_quality_falls_with_murk():
    scores = [assess(degrade(scene(), murk=m)).score for m in (0.1, 0.4, 0.9)]
    assert scores[0] > scores[1] > scores[2]


def test_noise_is_not_mistaken_for_contrast():
    rng = np.random.default_rng(0)
    noise = np.clip(rng.normal(120, 40, (480, 640, 3)), 0, 255).astype(np.uint8)
    assert assess(noise).level == "poor"


def test_black_is_too_dark():
    quality = assess(np.zeros((64, 64, 3), np.uint8))
    assert (quality.level, quality.reason) == ("poor", "too dark")


def test_a_clear_view_is_only_called_usable():
    assert assess(scene()).level == "usable"
