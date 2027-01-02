import cv2
import numpy as np

from hydrosearch.vision import sonar


def test_every_picture_gets_one_width_and_brighter_echoes():
    for width in (512, 1024):
        ready = sonar.prepare(np.full((1227, width, 3), 20, np.uint8))
        assert ready.shape == (1227, 512, 3)
        assert (ready == 100).all()
    assert sonar.prepare(np.full((10, 512, 3), 200, np.uint8)).max() == 255    #NOTE: no wrapping


def test_uncolour_gives_back_the_echo_strength():
    grey = np.arange(256, dtype=np.uint8).reshape(16, 16)
    back = sonar.uncolour(cv2.applyColorMap(grey, cv2.COLORMAP_INFERNO))
    assert back.shape == (16, 16, 3)
    assert np.abs(back[..., 0].astype(int) - grey).max() <= 1    #NOTE: near twins


def test_a_point_moves_with_the_flattened_fan():
    for x, y in ((466, 200), (300, 250), (700, 300)):
        fan = np.zeros((514, 932, 3), np.uint8)
        cv2.circle(fan, (x, y), 6, (255, 255, 255), -1)
        flat = sonar.unfan(fan, 512, 1000)
        ys, xs = np.nonzero(flat[..., 0] > 128)
        assert np.allclose(sonar.unfan_point(x, y, 512, 1000), [xs.mean(), ys.mean()], atol=2)


def test_near_is_at_the_top():
    assert sonar.unfan_point(466, 500, 512, 1000)[1] < sonar.unfan_point(466, 100, 512, 1000)[1]
