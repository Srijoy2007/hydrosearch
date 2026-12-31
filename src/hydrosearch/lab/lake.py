"""Try the sonar person finder in a new place: a diver in a German lake, seen by another sonar.

    python -m hydrosearch.lab.lake runs/sonar512/best.onnx --every 4    # a quick look
    python -m hydrosearch.lab.lake runs/sonar512/best.onnx

The lake labels are points, not boxes. So a diver counts as found when a box contains the point, and
every other box is a false alarm. That is easier than the UATD score, so don't compare the two.

A huge box would contain any point. So each score has a check beside it: the same boxes against the
diver's place in another picture. A model that really follows the diver scores far above its check.

The lake sonar draws a coloured fan. "as stored" gives the model that fan. The others flatten it
into the layout the model learned from. The data doesn't say how far the sonar looked, so we try
several distances. Only day 1 is used, which is val.
"""
import argparse
import sqlite3
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from hydrosearch.lab.tune import MAX_FALSE
from hydrosearch.vision import sonar
from hydrosearch.vision.detect import YoloDetector

DATA = Path("data")
ROWS_PER_METRE = 123            # in the UATD val pictures
REACHES = (5, 10, 15)           # metres
BRIGHTER = (1, 2, 5)
THRESHOLDS = [0.002, 0.005, *np.arange(0.01, 0.95, 0.01).round(2).tolist()]


def load_lake():
    """(file, x, y) for every lake picture with a point, x and y as shares of the picture."""
    db = sqlite3.connect(DATA / "library/library.db")
    rows = db.execute("SELECT file, left, top FROM pictures JOIN labels USING (file) "
                      "WHERE source = 'diver_sonar' AND sensor = 'sonar' AND split = 'val' "
                      "AND what = 'person' ORDER BY taken").fetchall()
    db.close()
    return rows


def views(photo):
    """Yield (name, picture, size of the flattened picture or None) for every way of showing it."""
    yield "as stored", photo, None
    grey = sonar.uncolour(photo)
    for reach in REACHES:
        flat = sonar.unfan(grey, sonar.WIDTH, reach * ROWS_PER_METRE)
        for alpha in BRIGHTER:
            yield (f"flat, {reach} m, x{alpha}", cv2.convertScaleAbs(flat, alpha=alpha),
                   flat.shape[1::-1])


def contains(boxes, point):
    """For each box: is the point inside it?"""
    low, high = boxes[:, :2], boxes[:, :2] + boxes[:, 2:4]
    return ((low <= point) & (point <= high)).all(axis=1)


def count(boxes, point):
    """One (diver found, false alarms) row per threshold. Only one box can be the diver."""
    inside, rows = contains(boxes, point), []
    for min_score in THRESHOLDS:
        kept = boxes[:, 4] >= min_score
        found = int((inside & kept).any())
        rows.append((found, int(kept.sum()) - found))
    return np.array(rows)


def score_part(job):
    """Counts for one share of the pictures: {view: rows of real and check counts}."""
    model, pictures = job
    cv2.setNumThreads(2)
    detector = YoloDetector(model, size=sonar.SIZE, min_score=THRESHOLDS[0])
    totals = {}
    for file, point, other in pictures:
        photo = cv2.imread(str(DATA / file))
        shape = np.array(photo.shape[1::-1])
        for name, picture, flat in views(photo):
            places = [np.array(p) * shape for p in (point, other)]
            if flat:
                places = [np.array(sonar.unfan_point(*p, *flat)) for p in places]
            boxes = detector(picture)
            totals[name] = totals.get(name, 0) + np.stack([count(boxes, p) for p in places])
    return totals


def best(counts, pictures):
    """The threshold that finds the diver most often within the false-alarm limit."""
    allowed = [i for i in range(len(counts)) if counts[i, 1] <= MAX_FALSE * pictures]
    return max(allowed, key=lambda i: (counts[i, 0], -counts[i, 1]), default=None)


def main():
    parser = argparse.ArgumentParser(description="Try the sonar model on the German lake")
    parser.add_argument("model", help=".onnx file")
    parser.add_argument("--every", type=int, default=1, help="use one picture in this many")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    rows = load_lake()[::args.every]
    # The check uses the picture half the list away, which is minutes earlier or later.
    others = rows[len(rows) // 2:] + rows[:len(rows) // 2]
    pictures = [(file, (x, y), other[1:]) for (file, x, y), other in zip(rows, others)]
    jobs = [(args.model, pictures[part::args.workers]) for part in range(args.workers)]
    with ProcessPoolExecutor(args.workers) as pool:
        parts = list(pool.map(score_part, jobs))

    print(f"{len(rows)} pictures, at most {MAX_FALSE} false alarms each")
    print(f"{'view':20}{'found':>8}{'check':>8}{'false':>8}{'score':>8}{'any box':>9}")
    for name in parts[0]:
        real, check = sum(part[name] for part in parts)
        i, j = best(real, len(rows)), best(check, len(rows))
        if i is None:
            print(f"{name:20}  too many false alarms at every threshold")
            continue
        chance = check[j, 0] / len(rows) if j is not None else 0
        print(f"{name:20}{real[i, 0] / len(rows):8.1%}{chance:8.1%}"
              f"{real[i, 1] / len(rows):8.3f}{THRESHOLDS[i]:8}{real[0, 0] / len(rows):9.1%}")
    print("any box: found at the lowest threshold, however many false alarms that costs")


if __name__ == "__main__":
    main()
