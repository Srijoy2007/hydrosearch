"""Compare raw, cleaned and combined views fairly, and choose the cleaning settings.

    python -m hydrosearch.lab.tune data/ready/val --model data/models/yolox_nano.onnx

A lower score threshold finds more people but gives more false alarms. So each view gets its own
threshold: the one that finds the most people within the same false-alarm limit.

The true boxes come from index.jsonl, one folder above the photos. A photo that isn't listed there
can have a YOLO .txt label instead: class x y w h, all 0 to 1, where x, y is the box centre.

--simulate is only for dry-land photos. It turns each photo into a short clip sinking from 2 m to 8 m.
"""
import argparse
import csv
import itertools
import json
from pathlib import Path

import cv2
import numpy as np

from hydrosearch.live.pipeline import merge
from hydrosearch.vision.clean import ALPHA, CLIP_LIMIT, GAIN_MAX, Cleaner
from hydrosearch.vision.detect import NO_BOXES, add_detector_options, iou, make_detector
from hydrosearch.vision.simulate import degrade

PHOTO_TYPES = {".jpg", ".jpeg", ".png", ".bmp"}
GAIN_MAXES = (1.5, 2.5, 3.5)
CLIP_LIMITS = (1.0, 2.0, 4.0)
ALPHAS = (0.05, 0.1, 0.3)
DEPTHS = (2, 3.5, 5, 6.5, 8)
MODES = ("raw", "clean", "raw+clean")
LOWEST_SCORE = 0.05         # the detector keeps even weak boxes, so we can try every threshold
MAX_FALSE = 0.1             # false alarms per photo


def is_test(path):
    """True for ready/test and everything inside it."""
    return "/ready/test/" in path.as_posix() + "/"


def label_path(photo_path):
    parts = list(photo_path.with_suffix(".txt").parts)
    if "images" in parts:
        parts[len(parts) - 1 - parts[::-1].index("images")] = "labels"
    return Path(*parts)


def read_boxes(path, photo_shape, person_class):
    """YOLO text -> array of [x, y, width, height] in pixels."""
    h, w = photo_shape[:2]
    boxes = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        cls, cx, cy, bw, bh = (float(v) for v in line.split()[:5])
        if int(cls) == person_class:
            boxes.append([(cx - bw / 2) * w, (cy - bh / 2) * h, bw * w, bh * h])
    return np.array(boxes, dtype=np.float32).reshape(-1, 4)


def read_index(folder):
    """Return {photo path: boxes} from index.jsonl, or {} if there isn't one."""
    index = folder.parent / "index.jsonl"
    if not index.is_file():
        return {}
    known = {}
    for text in index.read_text().splitlines():
        if not text.strip():
            continue
        line = json.loads(text)
        known[index.parent / line["file"]] = line["boxes"]
    return known


def to_pixels(boxes, photo_shape):
    """[left, top, right, bottom] from 0 to 1 -> array of [x, y, width, height] in pixels."""
    h, w = photo_shape[:2]
    rows = []
    for left, top, right, bottom in boxes:
        rows.append([left * w, top * h, (right - left) * w, (bottom - top) * h])
    # NOTE: reshape keeps four columns even when nobody is in the photo.
    return np.array(rows, dtype=np.float32).reshape(-1, 4)


def count_hits(found, truth, same=0.5):
    """Return (people found, false alarms). Each box can match only one person."""
    if len(found) == 0:
        return 0, 0
    if len(truth) == 0:
        return 0, len(found)
    found = found[np.argsort(-found[:, 4])]   # most confident goes first
    overlap = iou(found, truth)
    taken = set()
    for row in overlap:
        for i in np.argsort(-row):
            if row[i] >= same and int(i) not in taken:
                taken.add(int(i))
                break
    return len(taken), len(found) - len(taken)


def as_array(detections):
    return np.array([[*d.box, d.score] for d in detections], np.float32).reshape(-1, 5)


def load_clips(folder, simulate, murks, person_class, limit):
    """Yield (frames, true boxes), one clip at a time to save memory."""
    folder = Path(folder).resolve()
    known = read_index(folder)
    paths = sorted(p for p in folder.rglob("*") if p.suffix.lower() in PHOTO_TYPES)
    used = 0
    for path in paths:
        if limit and used >= limit:
            break
        photo = cv2.imread(str(path))
        if photo is None:
            print(f"skipped {path}: unreadable")
            continue
        label = label_path(path)
        if path in known:
            truth = to_pixels(known[path], photo.shape)
        elif label.is_file():
            truth = read_boxes(label, photo.shape, person_class)
        else:
            print(f"skipped {path}: no label")
            continue
        used += 1
        if not simulate:
            yield [photo], truth
            continue
        for murk in murks:
            yield [degrade(photo, depth=d, murk=murk, seed=i)
                   for i, d in enumerate(DEPTHS)], truth


def detect_all(clips, detector, all_settings):
    """Run the slow part once. Return one (truth, raw boxes, cleaned boxes) per photo, where
    cleaned boxes is a list with one entry for each of the settings."""
    photos = []
    for number, (clip, truth) in enumerate(clips, 1):
        print(f"clip {number}", end="\r", flush=True)
        cleaners = [Cleaner(**settings) for settings in all_settings]   # new video, new Cleaners
        for photo in clip:
            photos.append((truth, detector(photo), [detector(c(photo)) for c in cleaners]))
    return photos


def above(boxes, min_score):
    """The boxes the detector would have given with this score threshold."""
    return boxes[boxes[:, 4] >= min_score]


def hits_per_threshold(truth, raw, clean, thresholds):
    """Return one (people found, false alarms) row per threshold, for one photo."""
    rows, last_size = [], None
    for min_score in thresholds:
        # Cut first, then merge, because that is the order used on a real dive.
        kept_raw, kept_clean = above(raw, min_score), above(clean, min_score)
        size = len(kept_raw), len(kept_clean)
        if size != last_size:   # same size means the same boxes, so the last count still holds
            hits = count_hits(as_array(merge(kept_raw, kept_clean)), truth)
            last_size = size
        rows.append(hits)
    return np.array(rows)


def score(photos, all_settings, thresholds):
    """Return one result row for every view, setting and threshold."""
    people = sum(len(truth) for truth, _, _ in photos)
    if people == 0:
        raise SystemExit("no labelled people found, so there is nothing to measure")
    rows = []

    def add(mode, settings, hits):
        for min_score, (found, false) in zip(thresholds, hits):
            rows.append({"mode": mode, **settings, "min_score": min_score,
                         "recall": found / people, "false_per_frame": false / len(photos)})

    # Merging with no boxes changes nothing, so one function scores all three views.
    add("raw", {}, sum(hits_per_threshold(truth, raw, NO_BOXES, thresholds)
                       for truth, raw, _ in photos))
    for i, settings in enumerate(all_settings):
        add("clean", settings, sum(hits_per_threshold(truth, NO_BOXES, cleans[i], thresholds)
                                   for truth, _, cleans in photos))
        add("raw+clean", settings, sum(hits_per_threshold(truth, raw, cleans[i], thresholds)
                                       for truth, raw, cleans in photos))
    return rows


def choose(rows, mode, max_false):
    """The row of this view that finds the most people within the false-alarm limit.
    Ties go to fewer false alarms, then to the settings closest to the defaults."""
    defaults = {"gain_max": GAIN_MAX, "clip_limit": CLIP_LIMIT, "alpha": ALPHA}

    def rank(r):
        unchanged = sum(r.get(name) == value for name, value in defaults.items())
        return r["recall"], -r["false_per_frame"], unchanged

    allowed = [r for r in rows if r["mode"] == mode and r["false_per_frame"] <= max_false]
    return max(allowed, key=rank, default=None)


def main():
    parser = argparse.ArgumentParser(description="Tune cleaning by detection results")
    parser.add_argument("folder")
    parser.add_argument("--simulate", action="store_true", help="photos are from dry land")
    parser.add_argument("--murks", type=float, nargs="+", default=[0.1, 0.3, 0.5])
    parser.add_argument("--max-false", type=float, default=MAX_FALSE,
                        help="most false alarms per photo you will accept")
    parser.add_argument("--limit", type=int, default=0, help="use only this many photos")
    add_detector_options(parser)
    parser.set_defaults(min_score=LOWEST_SCORE)   # here it is only the lowest threshold to try
    args = parser.parse_args()

    folder = Path(args.folder).resolve()
    if not folder.is_dir():
        parser.error(f"folder not found: {folder}")
    if is_test(folder) or any(is_test(p) for p in folder.rglob("*")):
        parser.error("this folder is, or contains, data/ready/test. "
                     "That is saved for the final score.")

    # Alpha has no effect on single photos, so only try several when there are clips.
    alphas = ALPHAS if args.simulate else (ALPHA,)
    all_settings = [{"gain_max": g, "clip_limit": c, "alpha": a}
                    for g, c, a in itertools.product(GAIN_MAXES, CLIP_LIMITS, alphas)]
    try:
        detector = make_detector(args)
    except (OSError, ValueError, cv2.error) as error:
        parser.error(str(error))
    clips = load_clips(folder, args.simulate, args.murks, args.person_class, args.limit)
    photos = detect_all(clips, detector, all_settings)
    thresholds = np.arange(args.min_score, 0.95, 0.01).round(2).tolist()
    rows = score(photos, all_settings, thresholds)

    Path("runs").mkdir(exist_ok=True)
    with open("runs/tune.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, ["mode", "gain_max", "clip_limit", "alpha", "min_score",
                                       "recall", "false_per_frame"])
        writer.writeheader()
        writer.writerows(rows)

    best = {mode: choose(rows, mode, args.max_false) for mode in MODES}
    if None in best.values():
        raise SystemExit(f"no threshold keeps every view within {args.max_false} false alarms per "
                         "photo. See runs/tune.csv, then raise --max-false.")
    print(f"most people found with at most {args.max_false} false alarms per photo:")
    for mode, row in best.items():
        print(f"  {mode:10} {row['recall']:6.1%} of people, {row['false_per_frame']:.3f} "
              f"false alarms, score above {row['min_score']}")

    both = best["raw+clean"]   # the view the robot uses
    settings = {k: both[k] for k in ("gain_max", "clip_limit", "alpha")}
    print(f"raw+clean settings: {settings}")
    if both["recall"] <= best["raw"]["recall"]:
        print("Cleaning found nobody extra here. It may not be worth its cost.")
    Path("runs/best.json").write_text(json.dumps(
        {"settings": settings, "min_score": both["min_score"], "recall": both["recall"],
         "false_per_frame": both["false_per_frame"], "raw_recall": best["raw"]["recall"],
         "simulated": args.simulate}, indent=2))
    print("saved runs/tune.csv and runs/best.json")
    print(f"live.watch doesn't read the threshold: give it --min-score {both['min_score']}")


if __name__ == "__main__":
    main()
