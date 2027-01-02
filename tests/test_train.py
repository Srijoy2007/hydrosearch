import json
from pathlib import Path

import cv2
import numpy as np
import pytest

pytest.importorskip("torch")   # training tools are an optional install

from hydrosearch.data import library
from hydrosearch.lab import train


def test_boxes_move_with_the_photo():
    photo = np.zeros((360, 640, 3), np.uint8)
    photo[100:200, 50:150] = 255                      # one white square, off to the left
    for seed in range(20):
        square, boxes = train.move(photo, np.array([[50.0, 100, 100, 100]]),
                                   np.random.default_rng(seed))
        ys, xs = np.nonzero(square[..., 0] > 180)
        if len(boxes) == 0:
            assert len(xs) < 5 * train.SIZE
            continue
        x, y, w, h = boxes[0]
        assert np.allclose([x, y, x + w, y + h],
                           [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], atol=2)


def test_photos_never_come_from_test_or_the_skip_list(tmp_path, monkeypatch):
    skipped = train.NOT_EMPTY.read_text().splitlines()[-1]
    lines = [{"file": f, "split": s, "source": o, "boxes": []} for f, s, o in [
        ("train/a.jpg", "train", "vddc"), (skipped, "train", "vddc"),
        ("train/b.jpg", "train", "drowning"), ("test/c.jpg", "test", "vddc")]]
    (tmp_path / "index.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    monkeypatch.setattr(train, "READY", tmp_path)
    assert [x["file"] for x in train.load_index("train", False)] == ["train/a.jpg"]
    assert len(train.load_index("train", True)) == 2
    with pytest.raises(ValueError):
        train.load_index("test", False)


def test_the_skip_list_holds_only_training_photos():
    names = [n for n in Path(train.NOT_EMPTY).read_text().splitlines() if not n.startswith("#")]
    assert len(names) == len(set(names)) == 179
    assert all(n.startswith("train/vddc_") for n in names)


def test_learning_rate_climbs_then_falls():
    rates = [train.rate_at(step, 100, 10, 1.0) for step in range(100)]
    assert rates[0] < rates[5] < rates[9] == 1.0
    assert rates[10:] == sorted(rates[10:], reverse=True) and 0.05 <= rates[-1] < 0.06


def test_every_epoch_uses_each_photo_once_in_a_new_order():
    order = train.Shuffled(12, 4)
    orders = []
    for order.epoch in (1, 2, 1):
        orders.append([n for batch in order for _, n in batch])
    assert sorted(orders[0]) == list(range(12))
    assert orders[0] != orders[1] and orders[0] == orders[2]


def test_only_land_photos_are_made_to_look_underwater(tmp_path, monkeypatch):
    path, calls = tmp_path / "a.png", []
    cv2.imwrite(str(path), np.full((60, 80, 3), 200, np.uint8))
    monkeypatch.setattr(train, "degrade", lambda photo, **options: calls.append(1) or photo)
    for source, fewest, most in (("vddc", 0, 0), ("land", 10, 30)):
        calls.clear()
        photos = train.Photos([{"path": str(path), "source": source, "boxes": []}])
        for epoch in range(40):
            photos[(epoch, 0)]
        assert fewest <= len(calls) <= most


def test_sonar_pictures_come_from_the_database_but_never_from_test(tmp_path, monkeypatch):
    db = library.connect(tmp_path)
    library.add(db, "uatd", "", "", [
        {"file": f"library/{split}.png", "sensor": "sonar", "place": split, "split": split,
         "labels": [("person", (0.1, 0.2, 0.3, 0.4)), ("tyre", (0, 0, 1, 1))]}
        for split in ("train", "val", "test")])
    db.close()
    monkeypatch.setattr(train, "DATA", tmp_path)
    [line] = train.load_sonar("train")
    assert line["path"] == str(tmp_path / "library/train.png")
    assert line["boxes"] == [(0.1, 0.2, 0.3, 0.4)]   # the tyre is not a person
    with pytest.raises(ValueError):
        train.load_sonar("test")


def test_only_sonar_pictures_are_resized(tmp_path):
    path = tmp_path / "a.png"
    cv2.imwrite(str(path), np.full((60, 1024, 3), 20, np.uint8))
    assert train.open_picture({"path": str(path), "source": "sonar"}).shape == (60, 512, 3)
    assert train.open_picture({"path": str(path), "source": "vddc"}).shape == (60, 1024, 3)


def test_the_camera_model_keeps_the_size_the_robot_uses():
    assert train.SIZE == 416
    photo = np.zeros((60, 80, 3), np.uint8)
    for size in (416, 640):
        square, _ = train.move(photo, np.zeros((0, 4)), np.random.default_rng(0), size)
        assert square.shape == (size, size, 3)


def test_near_copies_are_left_out(tmp_path, monkeypatch):
    names = [n for n in train.NEAR_COPIES.read_text().splitlines() if not n.startswith("#")]
    assert len(names) == len(set(names)) == 98
    db = library.connect(tmp_path)
    library.add(db, "uatd", "", "", [
        {"file": file, "sensor": "sonar", "place": "p", "split": "train", "labels": []}
        for file in (names[0], "library/uatd/kept.png")])
    db.close()
    monkeypatch.setattr(train, "DATA", tmp_path)
    assert [x["path"] for x in train.load_sonar("train")] == [str(tmp_path / "library/uatd/kept.png")]
