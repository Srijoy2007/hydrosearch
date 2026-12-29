"""Prepare everyday dry-land photos, so the model also knows clothed people close to the camera.

    python -m hydrosearch.data.land

The underwater photos show mostly divers and swimmers. These come from COCO's 2017 validation set,
which the ready-made model never trained on. They go in data/land, apart from data/ready, because
their score answers a different question.
"""

import json
import shutil
import zipfile
from collections import defaultdict

from .fetch import DATA, get

LABELS = "annotations/instances_val2017.json"
PERSON = 1           # COCO's number for "person"
MOST_PEOPLE = 20     # training has room for this many in one photo
VAL_EVERY = 5        # one photo in five is kept back to measure the score


def read_labels(coco):
    """Return index lines, one per photo we can trust to have every person boxed."""
    boxes, unclear = defaultdict(list), set()
    for note in coco["annotations"]:
        if note["category_id"] != PERSON:
            continue
        if note["iscrowd"]:   # one outline around a whole crowd, so single people have no box
            unclear.add(note["image_id"])
        boxes[note["image_id"]].append(note["bbox"])
    lines = []
    for number, photo in enumerate(sorted(coco["images"], key=lambda p: p["id"])):
        people, w, h = boxes[photo["id"]], photo["width"], photo["height"]
        if photo["id"] in unclear or len(people) > MOST_PEOPLE:
            continue
        split = "val" if number % VAL_EVERY == 0 else "train"
        shares = [[x / w, y / h, (x + bw) / w, (y + bh) / h] for x, y, bw, bh in people]
        lines.append({"file": f"{split}/{photo['file_name']}", "source": "land", "scene": "land",
                      "split": split,
                      "boxes": [[round(min(max(v, 0), 1), 5) for v in box] for box in shares]})
    return lines


def prepare(photos, labels, out):
    """Build the set in a temporary folder and swap it in only when it is complete."""
    with zipfile.ZipFile(labels) as z:
        lines = read_labels(json.loads(z.read(LABELS)))
    fresh = out.with_name(out.name + ".new")
    shutil.rmtree(fresh, ignore_errors=True)
    for split in ("train", "val"):
        (fresh / split).mkdir(parents=True)
    with zipfile.ZipFile(photos) as z:
        for line in lines:
            name = line["file"].split("/")[1]
            (fresh / line["file"]).write_bytes(z.read(f"val2017/{name}"))
    (fresh / "index.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines))
    shutil.rmtree(out, ignore_errors=True)
    fresh.rename(out)
    return lines


def main():
    lines = prepare(get("coco_photos"), get("coco_labels"), DATA / "land")
    for split in ("train", "val"):
        part = [x for x in lines if x["split"] == split]
        print(f"{split}: {len(part)} photos, {sum(len(x['boxes']) for x in part)} people, "
              f"{sum(not x['boxes'] for x in part)} with nobody")


if __name__ == "__main__":
    main()
