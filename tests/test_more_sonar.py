import cv2
import numpy as np

from hydrosearch.data import more_sonar


def fan(spots):
    photo = np.random.default_rng(0).integers(8, 16, (660, 1197)).astype(np.uint8)
    for (x, y), light in spots:
        cv2.circle(photo, (x, y), 12, light, -1)
    return cv2.cvtColor(photo, cv2.COLOR_GRAY2BGR)


def test_a_victim_picture_is_cut_and_its_box_moves_along():
    photo = np.zeros((646, 1024), np.uint8)
    photo[200:240, 600:650] = 200
    made, [box] = more_sonar.cut_victim(photo, [(600, 200, 650, 240)])
    ys, xs = np.nonzero(made)
    rows, columns = made.shape
    found = (xs.min() / columns, ys.min() / rows, (xs.max() + 1) / columns, (ys.max() + 1) / rows)
    assert np.allclose(box, found, atol=1e-3)


def test_the_echo_near_the_known_place_is_marked_not_the_brightest():
    photo = fan([((600, 300), 120), ((900, 300), 250)])
    x, y = more_sonar.brightest(more_sonar.soften(photo, 13), 13, (620, 310))
    assert np.allclose((x * 1197, y * 660), (600, 300), atol=6)
    x, y = more_sonar.brightest(more_sonar.soften(photo, 13), 13)
    assert np.allclose((x * 1197, y * 660), (900, 300), atol=6)


def test_nothing_is_marked_where_nothing_stands_out():
    assert more_sonar.brightest(more_sonar.soften(fan([]), 13), 13, (600, 300)) is None
    assert more_sonar.point(None) == []


def test_a_new_scene_gets_a_new_number():
    one, two = np.array([1.0, 0]), np.array([0, 1.0])
    assert more_sonar.scenes([one, one, two, two, one]) == [0, 0, 1, 1, 2]


def test_blank_lines_in_litter_labels_are_skipped(tmp_path):
    base = tmp_path / "more_sonar/litter"
    for folder, name, text in (("polar", "a.png", ""),
                               ("annotations_navigation/polar_labels", "a.txt",
                                "9 0.5 0.5 0.2 0.1\n \n")):
        path = base / folder / "PVC_Blue_Square/1400_2" / name
        path.parent.mkdir(parents=True)
        path.write_text(text)
    [picture] = more_sonar.litter(tmp_path)
    [(what, box)] = picture["labels"]
    assert what == "pvc blue square" and np.allclose(box, (0.4, 0.45, 0.6, 0.55))
    assert picture["frequency"] == 1400 and "range" not in picture


def test_jet_colours_turn_back_into_echo_strength():
    grey = np.arange(256, dtype=np.uint8)[None]
    blue, green, red = np.moveaxis(cv2.applyColorMap(grey, cv2.COLORMAP_JET) // 8, 2, 0)
    back = more_sonar.jet_table()[blue, green, red].astype(int)
    assert abs(back - grey).max() <= 4


def test_a_blueview_picture_is_cut_and_its_point_moves_along():
    grey = np.zeros((714, 510), np.uint8)
    cv2.circle(grey, (300, 400), 6, 220, -1)
    photo = cv2.applyColorMap(grey, cv2.COLORMAP_JET)
    made, place = more_sonar.cut_blueview(photo, 20.4, 18, 714, (300 / 510, 400 / 714))
    ys, xs = np.nonzero(made > 150)
    assert made.shape == (714, 498)
    assert np.allclose((place[0] * 498, place[1] * 714), (xs.mean(), ys.mean()), atol=1)


def test_a_fixed_object_is_not_the_diver(tmp_path):
    folder = tmp_path / "more_sonar/basin/basin-dataset-2"
    (folder / "sonar").mkdir(parents=True)
    rows = ["filename,sonar_timestamp"]
    for number in range(30):
        photo = np.full((512, 512, 3), 20, np.uint8)
        cv2.circle(photo, (256, 320), 12, (255, 255, 255), -1)      #NOTE: the table
        cv2.circle(photo, (150 + 7 * number, 220), 9, (120, 120, 120), -1)
        cv2.imwrite(str(folder / f"sonar/{number}.png"), photo)
        rows.append(f"{number},{number / 7}")
    (folder / "samples.csv").write_text("\n".join(rows))
    made = list(more_sonar.basin_oculus(tmp_path))
    assert len(made) == 30 and all(line["labelled"] for line in made)
    for number, line in enumerate(made):
        x, y = line["labels"][0][1][:2]
        assert abs(x * 512 - 150 - 7 * number) < 8 and abs(y * 512 - 220) < 8


def test_a_lonely_jump_is_dropped():
    places = [(0.5, 0.5)] * 6 + [(0.9, 0.9)] + [(0.5, 0.5)] * 6
    kept = more_sonar.steady(places, 10)
    assert kept[6] is None and kept.count(None) == 1
