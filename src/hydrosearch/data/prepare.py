"""Turn the downloaded datasets into one clean set with a fair train, val and test split.

Every photo gets one label, "person". A whole scene goes to one split only, so the model is
always tested on places and people it has never seen.

Run: python -m hydrosearch.data.prepare [drowning] [vddc]
"""

import json
import multiprocessing
import re
import shutil
import sys
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .fetch import DATA, get

SIZE = 640
# NOTE: Video frames next to each other are almost the same photo, so keep one in STEP.
STEP = {"drowning": 5, "vddc": 10}
# NOTE: Average brightness change, from 0 to 255, below which two frames count as the same.
SAME = 1.5

# NOTE: Seen by eye: one man in dark shorts, one in white. Frames between the ranges are unclear
# and are left out.
SWIMMERS = (
    (0, 13307, "dark"), (37807, 65743, "white"), (65891, 66950, "dark"),
    (67000, 67900, "white"), (68000, 68082, "dark"))

# NOTE: The man in white is the harder one to see, so he is the test.
SPLITS = {
    "test": ("drowning_white", "barbados_scuba_001", "barbados_scuba_006", "barbados_scuba_007",
             "pool_flipper_003", "pool_scuba_002", "pool_scuba_003", "pool_scuba_004",
             "pool_swimmer_004"),
    "val": ("barbados_scuba_002", "pool_flipper_001", "pool_scuba_001", "pool_swimmer_003"),
    "train": ("drowning_dark", "barbados_scuba_003", "barbados_scuba_004", "barbados_scuba_005",
              "barbados_scuba_008", "barbados_scuba_009", "barbados_scuba_010",
              "barbados_scuba_011", "pool_flipper_002", "pool_scuba_005", "pool_swimmer_001",
              "pool_swimmer_002"),
}
SPLIT_OF = {scene: split for split, scenes in SPLITS.items() for scene in scenes}


@dataclass(frozen=True)
class Frame:
    source: str
    scene: str
    # NOTE: One camera run inside the scene. Frames are only compared within a clip.
    clip: str
    number: int
    photo: str
    label: str


def read_boxes(text):
    """YOLO lines to [left, top, right, bottom], as shares of the photo from 0 to 1."""
    boxes = []
    for line in text.splitlines():
        if not line.strip():
            continue
        _, x, y, w, h = map(float, line.split())
        box = [x - w / 2, y - h / 2, x + w / 2, y + h / 2]
        box = [min(max(v, 0.0), 1.0) for v in box]
        if box[2] - box[0] > 0.002 and box[3] - box[1] > 0.002:
            boxes.append([round(v, 5) for v in box])
    return boxes


def drowning_frames(folder):
    root = Path(folder) / "datasets"
    for photo in root.glob("images/*/*.jpg"):
        number = int(re.search(r"\d+", photo.stem)[0])
        who = next((w for a, b, w in SWIMMERS if a <= number <= b), None)
        if who:
            label = root / "labels" / photo.parent.name / f"{photo.stem}.txt"
            yield Frame("drowning", f"drowning_{who}", who, number, str(photo), str(label))


def vddc_frames(photos, labels):
    with zipfile.ZipFile(labels) as z:
        texts = {Path(n).stem: n for n in z.namelist() if n.endswith(".txt")}
    with zipfile.ZipFile(photos) as z:
        for name in z.namelist():
            # NOTE: Photos are "images/scene_A/0012.jpg". Their labels are "scene_A_0012.txt".
            found = re.fullmatch(r"images/((\w+_\d+)_\w+)/(\d+)\.jpg", name)
            key = f"{found[1]}_{found[3]}" if found else None
            if key in texts:
                yield Frame("vddc", found[2], found[1], int(found[3]), f"{photos}::{name}",
                            f"{labels}::{texts[key]}")


def thin(frames):
    """Keep one frame in STEP, in the order they were filmed."""
    clips = defaultdict(list)
    for f in sorted(frames, key=lambda f: (f.clip, f.number)):
        clips[f.clip].append(f)
    return [f for clip in clips.values() for f in clip[::STEP[clip[0].source]]]


class Reader:
    """Reads plain files and "archive.zip::inner/file", so big zips are never unpacked."""

    def __init__(self):
        self.open = {}

    def __call__(self, path):
        archive, _, inner = path.partition("::")
        if not inner:
            return Path(path).read_bytes()
        if archive not in self.open:
            self.open[archive] = zipfile.ZipFile(archive)
        return self.open[archive].read(inner)


def prepare_clip(job):
    """Shrink and save the photos of one clip. Returns their index lines and what was dropped."""
    frames, out = job
    cv2.setNumThreads(1)
    read, last, lines, dropped = Reader(), None, [], Counter()
    for f in frames:
        photo = cv2.imdecode(np.frombuffer(read(f.photo), np.uint8), cv2.IMREAD_COLOR)
        if photo is None:
            dropped["damaged"] += 1
            continue
        small = cv2.resize(photo, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
        if last is not None and np.abs(small - last).mean() < SAME:
            dropped["same as the one before"] += 1
            continue
        last = small
        scale = SIZE / max(photo.shape[:2])
        if scale < 1:
            photo = cv2.resize(photo, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        split = SPLIT_OF[f.scene]
        name = f"{split}/{f.source}_{f.clip}_{f.number:05d}.jpg"
        cv2.imwrite(str(out / name), photo, [cv2.IMWRITE_JPEG_QUALITY, 92])
        lines.append({"file": name, "source": f.source, "scene": f.scene, "split": split,
                      "boxes": read_boxes(read(f.label).decode())})
    return lines, dropped


def prepare(frames, out, workers=6):
    """Build the clean set in a temporary folder and swap it in only when it is complete."""
    unknown = {f.scene for f in frames} - set(SPLIT_OF)
    if unknown:
        raise ValueError(f"no split chosen for: {sorted(unknown)}")
    fresh = out.with_name(out.name + ".new")
    shutil.rmtree(fresh, ignore_errors=True)
    for split in SPLITS:
        (fresh / split).mkdir(parents=True)
    clips = defaultdict(list)
    for f in thin(frames):
        clips[f.clip].append(f)
    index, dropped = [], Counter()
    # NOTE: OpenCV can freeze in copied processes, so each worker starts from scratch.
    clean = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(workers, mp_context=clean) as pool:
        jobs = [(clip, fresh) for clip in sorted(clips.values(), key=len, reverse=True)]
        for lines, lost in pool.map(prepare_clip, jobs):
            index += lines
            dropped += lost
    index.sort(key=lambda line: line["file"])
    (fresh / "index.jsonl").write_text("".join(json.dumps(line) + "\n" for line in index))
    shutil.rmtree(out, ignore_errors=True)
    fresh.rename(out)
    return index, dropped


def summary(index):
    rows = [f"{'split':6} {'source':9} {'scenes':>6} {'photos':>7} {'people':>7} {'nobody':>7}"]
    for split in SPLITS:
        for source in sorted({x["source"] for x in index}):
            part = [x for x in index if x["split"] == split and x["source"] == source]
            if part:
                rows.append(
                    f"{split:6} {source:9} {len({x['scene'] for x in part}):6} {len(part):7} "
                    f"{sum(len(x['boxes']) for x in part):7} "
                    f"{sum(not x['boxes'] for x in part):7}")
    return "\n".join(rows)


def main():
    wanted = sys.argv[1:] or ["drowning", "vddc"]
    frames = []
    if "drowning" in wanted:
        frames += drowning_frames(get("drowning"))
    if "vddc" in wanted:
        frames += vddc_frames(get("vddc_photos"), get("vddc_labels"))
    missing = set(wanted) - {f.source for f in frames}
    if missing:
        raise SystemExit(f"no labelled photos found in: {sorted(missing)}")
    index, dropped = prepare(frames, DATA / "ready")
    print(f"{len(frames)} frames in, {len(index)} photos out. Dropped after thinning: "
          f"{dict(dropped)}")
    print(summary(index))


if __name__ == "__main__":
    main()
