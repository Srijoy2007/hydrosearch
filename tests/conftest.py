import sqlite3

import cv2
import numpy as np
import pytest


@pytest.fixture
def library(tmp_path, monkeypatch):
    pictures = pytest.importorskip("hydrosearch.lab.sonar_net.pictures")
    folder = tmp_path / "library"
    folder.mkdir()
    db = sqlite3.connect(folder / "library.db")
    db.execute("CREATE TABLE pictures (file, source, sensor, split, labelled, range, beams, "
               "frequency, recording)")
    db.execute("CREATE TABLE labels (file, what, left, top, right, bottom)")
    photo = np.random.default_rng(0).rayleigh(4, (1000, 512)).astype(np.uint8)
    photo[500:530, 200:240] = 150
    for name, split, what in (("a", "train", "person"), ("b", "train", "tyre"),
                              ("c", "val", "person"), ("d", "val", "tyre")):
        file = f"library/{name}.png"
        cv2.imwrite(str(tmp_path / file), photo)
        db.execute("INSERT INTO pictures VALUES (?, 'uatd', 'sonar', ?, 1, 10, 512, 720, 'g')",
                   (file, split))
        db.execute("INSERT INTO labels VALUES (?, ?, ?, 0.5, ?, 0.53)",
                   (file, what, 200 / 512, 240 / 512))
    fan = cv2.applyColorMap(np.full((514, 932), 9, np.uint8), cv2.COLORMAP_INFERNO)
    cv2.imwrite(str(tmp_path / "library/lake.png"), fan)
    db.execute("INSERT INTO pictures VALUES ('library/lake.png', 'diver_sonar', 'sonar', 'val', "
               "1, 10, 512, 1200, 'lake 1')")
    db.execute("INSERT INTO labels VALUES ('library/lake.png', 'person', 0.5, 0.4, 0.5, 0.4)")
    db.commit()
    db.close()
    monkeypatch.setattr(pictures, "DATA", tmp_path)
