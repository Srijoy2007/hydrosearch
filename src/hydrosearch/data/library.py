"""One small database that lists every picture we have, camera and sonar, with its labels.

    python -m hydrosearch.data.library              # add everything that is downloaded
    python -m hydrosearch.data.library --show       # what is inside

The list is data/library/library.db, a SQLite file. The pictures stay ordinary files beside it, so
any program can open them. Each source is replaced as a whole, so running this twice is safe.

Pictures from one place and time all go to one split. Neighbouring pictures are almost the same, so
mixing them would test the model on what it has already seen.
"""

import argparse
import csv
import io
import json
import re
import sqlite3
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from . import gather, more_sonar
from .fetch import DATA, SOURCES
from .prepare import SAME, read_boxes

TABLES = """
CREATE TABLE IF NOT EXISTS sources (name TEXT PRIMARY KEY, page TEXT, licence TEXT);
CREATE TABLE IF NOT EXISTS pictures (
    file TEXT PRIMARY KEY,      -- inside the data folder
    source TEXT NOT NULL REFERENCES sources(name),
    sensor TEXT NOT NULL CHECK (sensor IN ('camera', 'sonar')),
    place TEXT NOT NULL,        -- one place and time, never shared between splits
    split TEXT NOT NULL CHECK (split IN ('train', 'val', 'test')),
    labelled INTEGER NOT NULL,  -- 0: nobody checked it for people, so it is NOT an empty picture
    partner TEXT,               -- the camera picture taken together with this sonar picture
    taken REAL,                 -- seconds since 1970
    range REAL,                 -- how far the sonar looked, in metres
    frequency REAL,             -- of the sonar, in kHz
    beams INTEGER,              -- of the sonar
    recording TEXT,             -- near-copies share one name
    x REAL, y REAL, depth REAL, heading REAL,   -- where the robot was. For our own recordings
    lens TEXT                                   -- camera calibration. For our own recordings
);
CREATE TABLE IF NOT EXISTS labels (             -- shares of the picture, 0 to 1
    file TEXT NOT NULL REFERENCES pictures(file) ON DELETE CASCADE,
    what TEXT NOT NULL,                         -- "person", "tyre" and so on
    left REAL, top REAL, right REAL, bottom REAL    -- all on one spot when only a point is known
);
CREATE INDEX IF NOT EXISTS labels_file ON labels(file);
"""
COLUMNS = ("file", "source", "sensor", "place", "split", "labelled", "partner", "taken",
           "range", "frequency", "beams", "recording")
ADDED = {"frequency": "REAL", "beams": "INTEGER", "recording": "TEXT"}
LAKE_RANGE, LAKE_FREQUENCY, LAKE_BEAMS = 10.0, 1200.0, 512    #NOTE: zenodo.org/records/10373154
ALIKE = 0.85    #NOTE: near-copies


def connect(data=DATA):
    path = data / "library" / "library.db"
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.execute("PRAGMA foreign_keys = ON")
    db.executescript(TABLES)
    have = {row[1] for row in db.execute("PRAGMA table_info(pictures)")}
    for name, kind in ADDED.items():
        if name not in have:    #NOTE: older database
            db.execute(f"ALTER TABLE pictures ADD COLUMN {name} {kind}")
    return db


def add(db, source, page, licence, pictures):
    """Replace everything we know about one source. All of it is saved, or nothing."""
    with db:
        db.execute("DELETE FROM pictures WHERE source = ?", (source,))
        db.execute("INSERT OR REPLACE INTO sources VALUES (?, ?, ?)", (source, page, licence))
        for p in pictures:
            p = {"labelled": 1, **p, "source": source}
            db.execute(f"INSERT INTO pictures ({', '.join(COLUMNS)}) "
                       f"VALUES ({', '.join('?' * len(COLUMNS))})",
                       [p.get(c) for c in COLUMNS])
            db.executemany("INSERT INTO labels VALUES (?,?,?,?,?,?)",
                           [(p["file"], what, *box) for what, box in p["labels"]])
        mixed = db.execute("SELECT place FROM pictures GROUP BY place "
                           "HAVING COUNT(DISTINCT split) > 1").fetchall()
        if mixed:
            raise ValueError(f"one place is in two splits: {mixed}")


def indexed(folder, data):
    """Pictures that prepare.py or land.py already made. They stay where they are."""
    for text in (data / folder / "index.jsonl").read_text().splitlines():
        line = json.loads(text)
        # NOTE: Land photos are unrelated to each other, so the split itself is the "place".
        place = line["scene"] if folder == "ready" else f"land {line['split']}"
        yield line["source"], {"file": f"{folder}/{line['file']}", "sensor": "camera",
                               "place": place, "split": line["split"],
                               "labels": [("person", box) for box in line["boxes"]]}


def sonar_place(sound_speed, reach):
    """The recording session of a UATD picture, and its split.

    UATD's own test pictures are nearly all copies of training ones (docs/results.md). The speed of
    sound changes with the water, so it tells the sessions apart. Two of them contain bodies.
    """
    if sound_speed < 1470:
        return "uatd 1466", "train"
    if sound_speed < 1495:   # the second session with bodies, never used for training
        return ("uatd 1474 near", "val") if reach < 12 else ("uatd 1474 far", "test")
    return "uatd warm", "train"


def fingerprint(photo, reach):
    y = np.log1p(photo.astype(np.float32))
    y = cv2.resize(y, (photo.shape[1], round(reach * 20)), interpolation=cv2.INTER_AREA)
    y -= np.median(y, axis=1, keepdims=True)    #NOTE: same range
    spread = cv2.blur(np.median(np.abs(y), axis=1, keepdims=True), (1, 15))
    y = np.clip(y / (1.4826 * spread + 0.1), -3, 8)    #NOTE: even contrast
    y = cv2.resize(cv2.GaussianBlur(y, (0, 0), 2), (64, 64), interpolation=cv2.INTER_AREA).ravel()
    y -= y.mean()
    return y / (np.linalg.norm(y) + 1e-6)


def group(prints, alike=ALIKE):
    prints = np.stack(prints)
    groups = np.full(len(prints), -1)
    for first in range(len(prints)):
        if groups[first] >= 0:
            continue
        number, new = groups.max() + 1, [first]
        while len(new):
            groups[new] = number
            near = (prints @ prints[new].T > alike).any(axis=1)
            new = np.flatnonzero(near & (groups < 0))
    return groups.tolist()


def uatd_part(job):
    """Save one share of a UATD zip as small grey files, without losing any detail."""
    archive, part, parts, data = job
    cv2.setNumThreads(1)
    pictures = []
    with zipfile.ZipFile(archive) as z:
        photos = {Path(n).stem: n for n in z.namelist() if n.lower().endswith(".bmp")}
        for name in sorted(n for n in z.namelist() if n.endswith(".xml"))[part::parts]:
            text = z.read(name).decode()
            speed, reach, w, h = (float(re.search(f"<{key}>(.*?)</{key}>", text)[1])
                                  for key in ("soundspeed", "range", "width", "height"))
            frequency = float(re.search("<frequency>(.*?)k</frequency>", text)[1])
            place, split = sonar_place(speed, reach)
            photo = cv2.imdecode(np.frombuffer(z.read(photos[Path(name).stem]), np.uint8), 0)
            file = f"library/uatd/{archive.stem}_{Path(name).stem}.png"
            if not (data / file).exists():
                # NOTE: PNG loses nothing. A faint echo may be all we see of a body. The rename
                # comes last, so a picture that was cut off half way is never taken as finished.
                body = cv2.imencode(".png", photo)[1].tobytes()
                (data / f"{file}.new").write_bytes(body)
                (data / f"{file}.new").rename(data / file)
            labels = []
            for what, *corners in re.findall(
                    r"<name>(.*?)</name>.*?<xmin>(.*?)<.*?<ymin>(.*?)<"
                    r".*?<xmax>(.*?)<.*?<ymax>(.*?)<",
                    text, re.DOTALL):
                box = [float(v) / size for v, size in zip(corners, (w, h, w, h))]
                labels.append(("person" if what == "human body" else what, box))
            # NOTE: 8 of the 9,200 have an impossible box, such as a right side left of the left side.
            if any(not (0 <= x1 < x2 <= 1.01 and 0 <= y1 < y2 <= 1.01)
                   for _, (x1, y1, x2, y2) in labels):
                continue
            pictures.append({"file": file, "sensor": "sonar", "place": place, "split": split,
                             "range": reach, "frequency": frequency, "beams": int(w),
                             "labels": labels, "print": fingerprint(photo, reach)})
    return pictures


def uatd(data, workers=8):
    (data / "library/uatd").mkdir(parents=True, exist_ok=True)
    jobs = [(data / SOURCES[name].path, part, workers, data) for part in range(workers)
            for name in ("uatd_train", "uatd_test_1", "uatd_test_2")]
    with ProcessPoolExecutor(workers) as pool:
        pictures = [picture for part in pool.map(uatd_part, jobs) for picture in part]
    pictures.sort(key=lambda p: p["file"])
    for picture, number in zip(pictures, group([p.pop("print") for p in pictures])):
        picture["recording"] = f"uatd {number:04d}"
    return pictures


def diver_place(seconds):
    """The German diver recordings: an indoor tank in February 2022, then two days in a lake."""
    if seconds < 1_650_000_000:
        return "dfki tank", "train"
    return ("dfki lake day 1", "val") if seconds < 1_651_000_000 else ("dfki lake day 2", "test")


def diver_camera(data):
    """Divers with boxes. Skips the altered copies and frames that look like the one before."""
    folder = data / "library/diver_camera"
    folder.mkdir(parents=True, exist_ok=True)
    last = None
    with zipfile.ZipFile(data / SOURCES["diver_camera"].path) as z:
        # NOTE: "seconds_nanoseconds.jpg" is an original. One more "_2" means an altered copy.
        names = [n for n in z.namelist() if re.fullmatch(r".*/\d+_\d+\.jpg", n)]
        for name in sorted(names, key=lambda n: Path(n).stem):
            raw = z.read(name)
            photo = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            small = cv2.resize(photo, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
            if last is not None and np.abs(small - last).mean() < SAME:
                continue
            last = small
            taken = float(Path(name).stem.replace("_", "."))
            place, split = diver_place(taken)
            (folder / Path(name).name).write_bytes(raw)
            text = z.read(name.replace("/images/", "/labels/")[:-3] + "txt").decode()
            yield {"file": f"library/diver_camera/{Path(name).name}", "sensor": "camera",
                   "place": place, "split": split, "taken": taken,
                   "labels": [("person", box) for box in read_boxes(text)]}


def diver_sonar(data):
    """Sonar and camera pictures of one diver at the same moment. Sonar labels are points."""
    folder = data / "library/diver_sonar"
    folder.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(data / SOURCES["diver_sonar"].path) as z:
        def rows(name):
            found = next(n for n in z.namelist() if n.endswith("/" + name))
            return list(csv.DictReader(io.StringIO(z.read(found).decode())))

        files = {Path(n).name: n for n in z.namelist() if n.endswith(".jpg")}
        for number in range(1, 5):
            points = {r["image_name"]: (float(r["x"]), float(r["y"]))
                      for r in rows(f"tracking_sonar_coordinates_{number}.csv")}
            for row in rows(f"image_sonar_{number}.csv"):
                sonar, camera = row["sonar"], row["zed_right"]
                if sonar not in files or camera not in files:
                    continue
                for name in (camera, sonar):
                    (folder / name).write_bytes(z.read(files[name]))
                shape = cv2.imread(str(folder / sonar)).shape
                labels = []
                if sonar in points:
                    x, y = points[sonar][0] / shape[1], points[sonar][1] / shape[0]
                    labels = [("person", (x, y, x, y))]
                taken = float(Path(sonar).stem)
                place, split = diver_place(taken)
                same = {"place": place, "split": split, "taken": taken,
                        "recording": f"lake {number}"}
                file = f"library/diver_sonar/{camera}"
                # NOTE: Nobody boxed the diver in these camera pictures.
                yield {**same, "file": file, "sensor": "camera", "labelled": 0, "labels": []}
                yield {**same, "file": f"library/diver_sonar/{sonar}", "sensor": "sonar",
                       "partner": file, "labelled": int(bool(labels)), "labels": labels,
                       "range": LAKE_RANGE, "frequency": LAKE_FREQUENCY, "beams": LAKE_BEAMS}


def show(db):
    print(f"{'source':14}{'sensor':8}{'place':22}{'split':7}{'pictures':>9}{'unlabelled':>11}"
          f"{'people':>8}")
    for row in db.execute("""
            SELECT source, sensor, place, split, COUNT(*), SUM(labelled = 0),
                   SUM((SELECT COUNT(*) FROM labels WHERE file = p.file AND what = 'person'))
            FROM pictures p GROUP BY source, sensor, place, split 
            ORDER BY sensor, source, split"""):
        print("{:14}{:8}{:22}{:7}{:9,}{:11,}{:8,}".format(*row))


def main():
    parser = argparse.ArgumentParser(description="List every picture we have in one database")
    parser.add_argument("--show", action="store_true", help="only print what is inside")
    parser.add_argument("--more", nargs="*", metavar="set", choices=more_sonar.SETS,
                        help="only add these sets from gather.py, or all of them")
    args = parser.parse_args()
    db = connect()
    if args.more is not None:
        for name in args.more or more_sonar.SETS:
            folder, read = more_sonar.SETS[name]
            if not (DATA / "more_sonar" / folder).exists():
                print(f"{name}: not gathered yet")
                continue
            source = gather.SETS[folder].sources[-1]
            add(db, name, source.page, source.licence, list(read(DATA)))
    elif not args.show:
        old = {}
        for folder in ("ready", "land"):
            for source, picture in indexed(folder, DATA):
                old.setdefault(source, []).append(picture)
        info = {"vddc": SOURCES["vddc_photos"], "drowning": SOURCES["drowning"],
                "land": SOURCES["coco_photos"]}
        for source, pictures in old.items():
            add(db, source, info[source].page, info[source].licence, pictures)
        for source, read, zips in (
                ("diver_camera", diver_camera, ["diver_camera"]),
                ("diver_sonar", diver_sonar, ["diver_sonar"]),
                ("uatd", uatd, ["uatd_train", "uatd_test_1", "uatd_test_2"])):
            if all((DATA / SOURCES[name].path).exists() for name in zips):
                add(db, source, SOURCES[zips[0]].page, SOURCES[zips[0]].licence, read(DATA))
            else:
                print(f"{source}: not downloaded, so its old entries stay as they are")
    show(db)


if __name__ == "__main__":
    main()
