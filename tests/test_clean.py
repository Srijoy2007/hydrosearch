import numpy as np
import pytest

from hydrosearch.vision.clean import Cleaner, _rebuild, apply, apply_fast, estimate


def random_photo(tint=(1.0, 1.0, 1.0)):
    rng = np.random.default_rng(0)
    photo = rng.integers(0, 256, (120, 160, 3)) * np.array(tint)
    return photo.astype(np.uint8)


def spread(photo):
    means = photo.mean(axis=(0, 1))
    return means.max() - means.min()


def test_size_type_and_original_unchanged():
    photo = random_photo()
    before = photo.copy()
    out = apply(photo, estimate(photo))
    assert out.shape == photo.shape
    assert out.dtype == np.uint8
    assert np.array_equal(photo, before)


def test_green_tint_is_reduced():
    photo = random_photo(tint=(0.6, 1.0, 0.3))
    assert spread(apply(photo, estimate(photo))) < 0.5 * spread(photo)


def test_rebuild_known_answer():
    assert _rebuild(0.1, 0.6, 0.4) == pytest.approx(0.316)


def test_red_and_blue_are_not_swapped():
    photo = random_photo(tint=(0.9, 1.0, 0.2))  # red is the weak one
    shift_blue, shift_red = estimate(photo)[:2]
    assert shift_red > shift_blue


@pytest.mark.parametrize("value", [0, 255])
def test_black_and_white_do_not_crash(value):
    photo = np.full((64, 64, 3), value, np.uint8)
    correction = estimate(photo)
    assert np.allclose(correction, [0, 0, 1, 1, 1])
    assert apply(photo, correction).shape == photo.shape


def test_fast_version_is_identical():
    photo = random_photo(tint=(0.6, 1.0, 0.3))
    correction = estimate(photo)
    assert np.array_equal(apply(photo, correction), apply_fast(photo, correction))


BLUISH = np.full((64, 64, 3), (150, 120, 100), np.uint8)
GREENISH = np.full((64, 64, 3), (60, 180, 30), np.uint8)


def test_cleaner_moves_ten_percent_after_a_sudden_change():
    cleaner = Cleaner()
    cleaner(BLUISH)
    assert np.allclose(cleaner.correction, estimate(BLUISH))  # first: its own numbers
    cleaner(GREENISH)
    expected = 0.9 * estimate(BLUISH) + 0.1 * estimate(GREENISH)
    assert np.allclose(cleaner.correction, expected, atol=1e-5)
    assert cleaner.was_cut  # noticed, but not acted on by default


def test_cleaner_can_reset_on_a_cut():
    cleaner = Cleaner(reset_on_cut=True)
    cleaner(BLUISH)
    cleaner(GREENISH)
    assert np.allclose(cleaner.correction, estimate(GREENISH))
