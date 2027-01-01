import cv2
import numpy as np
import pytest

from hydrosearch.vision import fans, reader


#NOTE: a bright spot
def picture(name, x, y, rows=600):
    fan = fans.FANS[name]
    shape = (rows, round(rows * fan.wide))
    grey = np.random.default_rng(0).rayleigh(4, shape).astype(np.uint8)
    cv2.circle(grey, (round(x * shape[1]), round(y * rows)), 9, 200, -1)
    return grey if fan.colours is None else cv2.applyColorMap(grey, fan.colours)


@pytest.mark.parametrize("name", fans.FANS)
def test_a_label_lands_on_its_echo(name):
    for x, y in ((0.5, 0.5), (0.4, 0.4), (0.62, 0.3)):
        echo = reader.read(picture(name, x, y), name, 10, 512)[0]
        ys, xs = np.nonzero(echo > 5)
        middle = (xs.min() + xs.max() + 1) / 2, (ys.min() + ys.max() + 1) / 2
        assert np.allclose(middle, reader.to_cells(x, y, name, 10), atol=2)


@pytest.mark.parametrize("colours", [cv2.COLORMAP_PINK, cv2.COLORMAP_INFERNO])
def test_colours_turn_back_into_echo_strength(colours):
    assert (np.diff(fans.ramp(colours)) >= 0).all()
    grey = np.random.default_rng(0).integers(0, 256, (200, 200)).astype(np.uint8)
    back = fans.strength(cv2.applyColorMap(grey, colours), colours)
    assert abs(back - grey).max() <= 1.01     #NOTE: pink repeats two


def test_another_shape_is_refused():
    with pytest.raises(ValueError, match="fan"):
        fans.FANS["umdd"].read(np.zeros((500, 500, 3), np.uint8))


def test_a_decibel_picture_keeps_its_ends_and_is_undone_by_the_log():
    grey = np.array([0, 51, 255], np.float32)
    echo = np.expm1(grey * fans.STRETCH)
    assert np.allclose(echo[[0, 2]], (0, 255), atol=1e-3)
    assert np.allclose(np.log1p(echo) / np.log1p(echo[2]), grey / 255)
