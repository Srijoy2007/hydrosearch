import cv2
import numpy as np
import pytest

from hydrosearch.vision import reader


def speckle(rows, columns):
    return np.random.default_rng(0).rayleigh(4, (rows, columns)).astype(np.float32)


#NOTE: 1.7 m bar
def target(distance, reach, beams=512):
    rows = round(reach * 103)
    photo = speckle(rows, beams)
    r = (np.arange(rows)[:, None] + 0.5) / rows * reach
    angle = np.radians(((np.arange(beams) + 0.5) / beams * 2 - 1) * 60)
    across, ahead = r * np.sin(angle), r * np.cos(angle)
    photo[(abs(across) < 0.85) & (abs(ahead - distance) < 0.2)] = 100
    return photo


def bright(echo):
    ys, xs = np.nonzero(echo > 5)
    return np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])


def test_a_person_has_the_same_size_at_every_distance():
    for distance, reach in ((5, 10), (5, 25), (20, 25)):
        left, top, right, bottom = bright(reader.read(target(distance, reach), "uatd", reach, 512)[0])
        assert abs(right - left - 1.7 / reader.CELL) <= 4
        assert abs((top + bottom) / 2 * reader.CELL - distance) < 0.1


def test_a_louder_sonar_gives_the_same_picture():
    quiet = target(5, 10)
    before, after = (reader.read(p, "uatd", 10, 512) for p in (quiet, quiet * 3))
    assert abs(before[:2] - after[:2]).mean() < 0.05


def test_every_beam_counts():
    ping = reader.Ping(np.zeros((200, 1024), np.float32), 10, 60, 1024)
    for beam in range(500, 510):
        ping.echo[:] = 0
        ping.echo[40, beam] = 100    #NOTE: 2 m
        assert reader.average_beams(ping).echo[40, 505] > 0


def test_a_fixed_line_disappears():
    photo = speckle(1000, 512)
    photo[:, 255:257] *= 3
    lined = reader.read(photo, "uatd", 10, 512, steps=(reader.shrink, reader.level_range))
    clean = reader.read(photo, "uatd", 10, 512)
    assert lined[0, 100:190, 447:449].mean() > 1.5
    assert abs(clean[0, 100:190, 447:449].mean()) < 0.2


def test_a_person_stands_out_on_a_bright_patch():
    echo = np.random.default_rng(0).normal(0, 0.3, reader.GRID)
    echo[100:300, 300:500] += 3
    echo[190:200, 390:410] += 3
    contrast = reader.local_contrast(echo, np.ones(reader.GRID))
    assert contrast[190:200, 390:410].mean() > 5
    assert abs(contrast[200:240, 420:450].mean()) < 1


def test_cells_outside_the_fan_are_empty():
    made = reader.read(target(5, 10), "uatd", 10, 512)
    valid = made[reader.CHANNELS.index("valid")]
    assert made.shape == (len(reader.CHANNELS), *reader.GRID)
    assert np.isfinite(made).all() and (made[:, valid == 0] == 0).all()


def test_a_uatd_label_lands_on_its_echo():
    for x, y in ((0.5, 0.5), (0.2, 0.8), (0.9, 0.3)):
        photo = speckle(1227, 512)
        cv2.circle(photo, (round(x * 512), round(y * 1227)), 9, 200, -1)
        left, top, right, bottom = bright(reader.read(photo, "uatd", 10, 512)[0])
        at = reader.to_cells(x, y, "uatd", 10)
        assert np.allclose([(left + right) / 2, (top + bottom) / 2], at, atol=2)


def test_a_lake_label_lands_on_its_echo():
    for x, y in ((0.5, 0.4), (0.3, 0.5), (0.75, 0.6)):
        grey = speckle(514, 932).astype(np.uint8)
        cv2.circle(grey, (round(x * 932), round(y * 514)), 8, 200, -1)
        photo = cv2.applyColorMap(grey, cv2.COLORMAP_INFERNO)
        left, top, right, bottom = bright(reader.read(photo, "diver_sonar", 10, 512)[0])
        at = reader.to_cells(x, y, "diver_sonar", 10)
        assert np.allclose([(left + right) / 2, (top + bottom) / 2], at, atol=2)


def test_a_box_holds_its_whole_curved_echo():
    photo = speckle(1227, 512)
    photo[400:500, 300:420] = 200
    box = (300 / 512, 400 / 1227, 420 / 512, 500 / 1227)
    echo = bright(reader.read(photo, "uatd", 10, 512)[0])
    assert np.allclose(reader.box_to_cells(box, "uatd", 10), echo, atol=2)


def test_unknown_settings_are_refused():
    photo = speckle(1000, 512)
    for source, reach, beams in (("new", 10, 512), ("uatd", None, 512), ("uatd", 10, None),
                                 ("uatd", 40, 512)):
        with pytest.raises(ValueError):
            reader.read(photo, source, reach, beams)
    with pytest.raises(ValueError):
        reader.read(np.zeros((100, 100, 3), np.uint8), "diver_sonar", 10, 512)


def test_a_box_for_fading_covers_its_echo():
    fan = reader.SONARS["umdd"]
    rows, columns = 660, 1197
    grey = np.zeros((rows, columns), np.uint8)
    grey[300:340, 700:760] = 200
    flat = fan.read(cv2.applyColorMap(grey, fan.colours))
    ys, xs = np.nonzero(flat > 100)
    box = (700 / columns, 300 / rows, 760 / columns, 340 / rows)
    left, top, right, bottom = reader.box_to_beams(box, "umdd")
    found = xs.min() / 512, ys.min() / rows, (xs.max() + 1) / 512, (ys.max() + 1) / rows
    assert np.allclose((left, top, right, bottom), found, atol=0.01)


def test_a_uatd_box_stays_the_same_for_fading():
    assert np.allclose(reader.box_to_beams((0.2, 0.3, 0.4, 0.5), "uatd"), (0.2, 0.3, 0.4, 0.5))


def test_a_box_that_touches_the_sonar_still_works():
    for half_size in (0, 0.1):
        made = reader.box_to_beams((0.4, 0, 0.6, 0.1), "uatd", half_size)
        assert np.isfinite(made).all() and made[0] < made[2] and made[1] < made[3]
