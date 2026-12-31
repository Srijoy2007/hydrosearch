"""The final camera score, on the test photos. Everything must be chosen before this runs.

    python -m hydrosearch.lab.final MODEL --min-score 0.47

Pick the model and the score threshold on val, then run this once for each model. Never go back and
change a setting because of what it prints: then the test would no longer be a test.

AP50 sums up every score threshold in one number from 0 to 1. Sort all boxes by score and walk down
the list. At each step, work out the share of boxes so far that are right (precision) and the share
of people found so far (recall). AP50 is the average precision over all recall values. The 50 means
a box is right when it overlaps the person by at least 0.5.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from hydrosearch.lab.tune import count_hits, to_pixels
from hydrosearch.vision.detect import YoloDetector, iou

READY = Path("data/ready")
LOWEST_SCORE = 0.01     # AP50 needs the weak boxes too


def right_boxes(found, truth, same=0.5):
    """[score, 1 if right else 0] for every box. Each person can be matched once."""
    found = found[np.argsort(-found[:, 4])]
    taken, rows = set(), []
    for box, overlap in zip(found, iou(found, truth)):
        free = [i for i in range(len(truth)) if i not in taken and overlap[i] >= same]
        if free:
            taken.add(max(free, key=lambda i: overlap[i]))
        rows.append((box[4], float(bool(free))))
    return np.array(rows).reshape(-1, 2)


def average_precision(rows, people):
    """AP50 from every box of every photo."""
    if len(rows) == 0:
        return 0.0
    right = rows[np.argsort(-rows[:, 0], kind="stable"), 1]
    recall = np.cumsum(right) / people
    precision = np.cumsum(right) / np.arange(1, len(right) + 1)
    # At each recall, use the best precision still to come, as the usual definition does.
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    return float((np.diff(recall, prepend=0) * precision).sum())


def score_part(job):
    """For one share of the photos: (source, people, boxes with right or wrong, found, false)."""
    model, min_score, lines = job
    cv2.setNumThreads(2)
    detector = YoloDetector(model, min_score=LOWEST_SCORE)
    results = []
    for line in lines:
        photo = cv2.imread(str(READY / line["file"]))
        truth, boxes = to_pixels(line["boxes"], photo.shape), detector(photo)
        kept = boxes[boxes[:, 4] >= min_score]
        results.append((line["source"], len(truth), right_boxes(boxes, truth),
                        *count_hits(kept, truth)))
    return results


def main():
    parser = argparse.ArgumentParser(description="Final camera score on the test photos")
    parser.add_argument("model", help=".onnx file")
    parser.add_argument("--min-score", type=float, required=True, help="chosen on val")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    lines = [json.loads(text) for text in (READY / "index.jsonl").read_text().splitlines()]
    lines = [line for line in lines if line["split"] == "test"]
    jobs = [(args.model, args.min_score, lines[part::args.workers])
            for part in range(args.workers)]
    with ProcessPoolExecutor(args.workers) as pool:
        results = [row for part in pool.map(score_part, jobs) for row in part]

    print(f"{args.model}, score above {args.min_score}")
    print(f"{'photos of':12}{'photos':>8}{'people':>8}{'AP50':>8}{'found':>8}{'false':>8}")
    for name in ("all", *sorted({row[0] for row in results})):
        some = [row for row in results if name in ("all", row[0])]
        people = sum(row[1] for row in some)
        ap = average_precision(np.concatenate([row[2] for row in some]), people)
        print(f"{name:12}{len(some):8,}{people:8,}{ap:8.3f}{sum(r[3] for r in some) / people:8.1%}"
              f"{sum(r[4] for r in some) / len(some):8.3f}")
    print("found and false: at the chosen score. false: false alarms per photo")


if __name__ == "__main__":
    main()
