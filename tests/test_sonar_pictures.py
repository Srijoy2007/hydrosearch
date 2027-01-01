import numpy as np
import pytest

from hydrosearch.vision import reader

pytest.importorskip("torch")
pictures = pytest.importorskip("hydrosearch.lab.sonar_net.pictures")


def test_a_picture_comes_with_its_objects(library):
    lines = pictures.load("train")
    made, objects, known, number = pictures.Pictures(lines, training=False)[0, 0]
    assert made.shape == (len(reader.CHANNELS), *reader.GRID)
    kind, left, top, right, bottom = objects[0].tolist()
    assert pictures.KINDS[int(kind)] == "person" and number == 0
    echo = made[0].numpy()
    inside = echo[int(top) + 1:int(bottom), int(left) + 1:int(right)]
    assert np.median(inside) > 5
    assert known.tolist() == pytest.approx([0.4, 0.6, 0.5])


def test_training_changes_pictures_and_val_does_not(library):
    lines = pictures.load("train")
    training, plain = (pictures.Pictures(lines, training=t) for t in (True, False))
    assert (training[1, 0][0] == training[1, 0][0]).all()
    assert (training[1, 0][0] != training[2, 0][0]).any()
    assert (plain[1, 0][0] == plain[2, 0][0]).all()


def test_a_lake_label_is_a_point(library):
    lake = pictures.load("val", "diver_sonar")
    objects = pictures.Pictures(lake, training=False)[0, 0][1]
    assert lake[0]["points"] and (objects[0, 1:3] == objects[0, 3:5]).all()


def test_forbidden_pictures_are_refused(library):
    with pytest.raises(ValueError):
        pictures.load("test")
    with pytest.raises(ValueError):
        pictures.load("train", "diver_sonar")
    with pytest.raises(ValueError):
        pictures.Pictures(pictures.load("val", "diver_sonar"), training=True)


def test_people_fill_their_share_and_small_groups_are_not_overused():
    def line(kind, recording):
        return {"kinds": [kind], "recording": recording}
    lines = [line(0, "big")] * 300 + [line(0, "one")] + [line(1, "x")] * 1700
    order = pictures.Balanced(lines, 8)
    drawn = np.array([n for batch in order for _, n in batch])
    assert len(drawn) == 2000 and abs((drawn < 301).mean() - pictures.PEOPLE) < 0.01
    assert (drawn == 300).sum() < 25
    others = drawn[drawn > 300]
    assert len(set(others)) == len(others)
    first = list(order)
    assert first == list(order)
    order.epoch = 1
    assert first != list(order)


def test_val_visits_every_picture_once():
    assert [n for batch in pictures.InOrder(range(10), 4) for _, n in batch] == list(range(10))


def test_a_batch_keeps_objects_apart(library):
    lines = pictures.load("train")
    order = pictures.InOrder(lines, 2)
    made, objects, known, numbers = next(iter(pictures.loader(
        pictures.Pictures(lines, training=False), order, workers=0)))
    assert made.shape[0] == 2 and len(objects) == 2 and known.shape == (2, 3)
    assert numbers == [0, 1]
