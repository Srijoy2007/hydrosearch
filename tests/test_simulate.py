import numpy as np

from hydrosearch.vision.simulate import degrade


def scene():
    rng = np.random.default_rng(1)
    return rng.integers(0, 256, (120, 160, 3), dtype=np.uint8)


def test_size_type_and_repeatable():
    photo = scene()
    before = photo.copy()
    a, b = degrade(photo), degrade(photo)
    assert a.shape == photo.shape and a.dtype == np.uint8
    assert np.array_equal(a, b)
    assert np.array_equal(photo, before)


def test_red_fades_with_depth():
    def red_share(depth):
        m = degrade(scene(), depth=depth, murk=0).mean(axis=(0, 1))
        return m[2] / m.sum()
    assert red_share(10) < red_share(3) < red_share(0)


def test_murk_lowers_contrast():
    assert degrade(scene(), murk=0.8).std() < degrade(scene(), murk=0.1).std()
