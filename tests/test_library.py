import sqlite3
import zipfile

import cv2
import numpy as np
import pytest

from hydrosearch.data import library
from hydrosearch.data.fetch import SOURCES


def picture(file, place="lake", split="train", **more):
    return {"file": file, "sensor": "camera", "place": place, "split": split,
            "labels": [("person", (0.1, 0.2, 0.3, 0.4))], **more}


def count(db, table):
    return db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


def test_adding_a_source_twice_replaces_it(tmp_path):
    db = library.connect(tmp_path)
    for files in ("abc", "ab"):
        library.add(db, "s", "page", "licence", [picture(f) for f in files])
    assert (count(db, "pictures"), count(db, "labels"), count(db, "sources")) == (2, 2, 1)


def test_a_place_in_two_splits_is_refused_and_nothing_changes(tmp_path):
    db = library.connect(tmp_path)
    library.add(db, "s", "page", "licence", [picture("a")])
    with pytest.raises(ValueError, match="lake"):
        library.add(db, "other", "page", "licence", [picture("b", split="test")])
    assert count(db, "pictures") == 1


def test_only_known_sensors_are_allowed(tmp_path):
    with pytest.raises(sqlite3.IntegrityError):
        library.add(library.connect(tmp_path), "s", "p", "l", [picture("a", sensor="radar")])


def test_sonar_sessions_with_bodies_stay_apart():
    assert library.sonar_place(1466.2, 10) == ("uatd 1466", "train")
    assert library.sonar_place(1473.7, 10) == ("uatd 1474 near", "val")
    assert library.sonar_place(1473.7, 15) == ("uatd 1474 far", "test")


def test_sonar_pictures_are_kept_exactly_and_broken_labels_skipped(tmp_path):
    echoes = np.random.default_rng(0).integers(0, 30, (200, 100), np.uint8)
    notes = ("<range>10.0</range><soundspeed>1466.1</soundspeed><frequency>1200k</frequency><width>100</width>"
             "<height>200</height><object><name>human body</name><bndbox><xmin>10</xmin>"
             "<ymin>20</ymin><xmax>30</xmax><ymax>60</ymax></bndbox></object>")
    broken = notes.replace("<xmax>30<", "<xmax>9<")
    archive = tmp_path / "uatd_train.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("a/images/1.bmp", cv2.imencode(".bmp", cv2.merge([echoes] * 3))[1].tobytes())
        z.writestr("a/images/2.bmp", cv2.imencode(".bmp", echoes)[1].tobytes())
        z.writestr("a/annotations/1.xml", notes)
        z.writestr("a/annotations/2.xml", broken)
    (tmp_path / "library/uatd").mkdir(parents=True)
    [made] = library.uatd_part((archive, 0, 1, tmp_path))
    assert made["labels"] == [("person", [0.1, 0.1, 0.3, 0.3])]
    assert (made["frequency"], made["beams"], made["range"]) == (1200, 100, 10)
    assert (cv2.imread(str(tmp_path / made["file"]), 0) == echoes).all()


def test_altered_copies_and_repeated_frames_are_skipped(tmp_path):
    path = tmp_path / SOURCES["diver_camera"].path
    path.parent.mkdir()
    photos = {"1650000001_5": 50, "1650000001_5_2": 200, "1650000002_5": 50, "1650000003_5": 90}
    with zipfile.ZipFile(path, "w") as z:
        for name, grey in photos.items():
            body = cv2.imencode(".jpg", np.full((64, 64, 3), grey, np.uint8))[1].tobytes()
            z.writestr(f"d/train/images/{name}.jpg", body)
            z.writestr(f"d/train/labels/{name}.txt", "0 0.5 0.5 0.2 0.2")
    made = list(library.diver_camera(tmp_path))
    assert [p["file"].split("/")[-1] for p in made] == ["1650000001_5.jpg", "1650000003_5.jpg"]


def test_near_copies_share_a_recording():
    rng = np.random.default_rng(0)
    scenes = [cv2.GaussianBlur(rng.random((400, 200)).astype(np.float32), (0, 0), 9) for _ in "ab"]
    scenes = [((s - s.min()) / np.ptp(s) * 200) for s in scenes]
    photos = [np.clip(s + rng.normal(0, 5, s.shape), 0, 255) for s in scenes for _ in range(3)]
    assert library.group([library.fingerprint(p, 10) for p in photos]) == [0, 0, 0, 1, 1, 1]


def test_an_older_database_gets_the_new_columns(tmp_path):
    db = library.connect(tmp_path)
    for name in library.ADDED:
        db.execute(f"ALTER TABLE pictures DROP COLUMN {name}")
    db.commit()
    db.close()
    db = library.connect(tmp_path)
    library.add(db, "s", "page", "licence", [picture("a", frequency=720, beams=512)])
    assert db.execute("SELECT frequency, beams FROM pictures").fetchone() == (720, 512)
