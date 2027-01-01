import cv2
import numpy as np
import pytest

from hydrosearch.data import mark

FILES = [f"{n}.png" for n in range(7)]


def person(x, y):
    return "person", x, y


def test_the_diver_moves_in_a_line_between_two_clicks():
    places = mark.fill(FILES, {"0.png": person(0.2, 0.5), "3.png": person(0.5, 0.2)})
    assert places["1.png"] == pytest.approx((0.3, 0.4))
    assert set(places) == set(FILES[:4])


def test_nobody_is_only_filled_between_two_nobodies():
    marks = {"0.png": ("nobody", 0, 0), "3.png": ("nobody", 0, 0), "6.png": person(0.5, 0.5)}
    places = mark.fill(FILES, marks)
    assert places["1.png"] is None and places["2.png"] is None
    assert "4.png" not in places and "5.png" not in places


def test_an_unsure_picture_and_its_neighbours_stay_unlabelled():
    marks = {"0.png": person(0.1, 0.1), "3.png": ("unsure", 0, 0), "6.png": person(0.5, 0.5)}
    assert set(mark.fill(FILES, marks)) == {"0.png", "6.png"}


def test_only_nobody_marks_in_the_named_recordings_are_asked_again():
    todo = [(["a_0.png", "a_3.png"], 0), (["a_0.png", "a_3.png"], 1), (["b_0.png"], 0)]
    marks = {"a_0.png": ("nobody", 0, 0), "a_3.png": person(0.5, 0.5), "b_0.png": ("nobody", 0, 0)}
    assert mark.doubtful(todo, marks, ["a_"]) == todo[:1]


def test_the_last_picture_is_always_asked():
    assert mark.stops(FILES) == [0, 3, 6]
    assert mark.stops(FILES[:6]) == [0, 3, 5]


def test_marks_survive_saving(tmp_path):
    marks = {"a.png": person(0.25, 0.75), "b.png": ("nobody", 0, 0)}
    path = tmp_path / "marks/some.csv"
    mark.save(path, marks)
    assert mark.load(path) == marks and mark.load(tmp_path / "none.csv") == {}


def test_a_click_becomes_a_share_of_the_picture(tmp_path, monkeypatch):
    cv2.imwrite(str(tmp_path / "a.png"), np.zeros((400, 700, 3), np.uint8))
    photo = mark.picture("a.png", tmp_path)
    assert photo.shape[:2] == (800, 1400)
    monkeypatch.setattr(mark, "picture", lambda file: photo.copy())
    monkeypatch.setattr(cv2, "imshow", lambda *_: None)
    monkeypatch.setattr(cv2, "waitKey", lambda _: 255)
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *_: 1)
    monkeypatch.setattr(cv2, "setMouseCallback",
                        lambda _, call: call(cv2.EVENT_LBUTTONDOWN, 350, 600, 0, None))
    assert mark.ask(["a.png"], 0, "", None) == ("person", 0.25, 0.75)


def test_every_video_is_its_own_recording(tmp_path):
    folder = tmp_path / "library/swimmers"
    folder.mkdir(parents=True)
    for name in ("b_1_00000", "a_1_00005", "a_1_00000"):
        (folder / f"{name}.png").touch()
    one, two = mark.recordings("swimmers", tmp_path)
    assert one == ["library/swimmers/a_1_00000.png", "library/swimmers/a_1_00005.png"]
    assert two == ["library/swimmers/b_1_00000.png"]
