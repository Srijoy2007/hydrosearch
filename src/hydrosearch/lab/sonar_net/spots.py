import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from hydrosearch.lab.sonar_net import pictures
from hydrosearch.vision import reader

MOST = 16               #NOTE: spots per picture
APART = 15              #NOTE: cells, 0.75 metres
BLUR = 4                #NOTE: cells, 0.2 metres
ROWS, COLUMNS = 80, 64
STEP = 1.25             #NOTE: cells, 0.0625 metres
BEFORE = 24             #NOTE: rows nearer than the spot
SCALE, OUTSIDE = 15, -128       #NOTE: small storage
PER_RECORDING = 60


#NOTE: echo on the metre grid
def level(photo, line):
    ping = reader.open_ping(photo, line["source"], line["reach"], line["beams"])
    for step in reader.STEPS:
        ping = step(ping)
    return reader.to_metres(ping)


#NOTE: x, y, strength
def find(echo, valid):
    soft = cv2.GaussianBlur(echo, (0, 0), BLUR)
    soft[cv2.erode(valid, np.ones((9, 9))) == 0] = -np.inf
    soft[:int(0.75 / reader.CELL)] = -np.inf        #NOTE: sonar itself
    top = (soft == cv2.dilate(soft, np.ones((9, 9)))) & np.isfinite(soft)
    ys, xs = np.nonzero(top)
    spots = []
    for i in np.argsort(-soft[ys, xs], kind="stable"):
        if all(np.hypot(xs[i] - x, ys[i] - y) >= APART for x, y, _ in spots):
            spots.append((xs[i], ys[i], soft[ys[i], xs[i]]))
            if len(spots) == MOST:
                break
    return np.array(spots, np.float32).reshape(-1, 3)


#NOTE: down is away from the sonar
def cut(echo, valid, x, y):
    across, ahead = x + 0.5 - reader.GRID[1] / 2, y + 0.5
    far = max(np.hypot(across, ahead), 1e-6)
    away, side = np.array([across, ahead]) / far, np.array([ahead, -across]) / far
    down = ((np.arange(ROWS) - BEFORE) * STEP)[:, None]
    right = ((np.arange(COLUMNS) - COLUMNS / 2 + 0.5) * STEP)[None]
    at_x = (x + down * away[0] + right * side[0]).astype(np.float32)
    at_y = (y + down * away[1] + right * side[1]).astype(np.float32)
    piece = cv2.remap(echo, at_x, at_y, cv2.INTER_LINEAR, borderValue=0)
    seen = cv2.remap(valid, at_x, at_y, cv2.INTER_NEAREST, borderValue=0)
    return np.where(seen > 0, np.round(piece * SCALE), OUTSIDE).astype(np.int8)


def people(line):
    objects = pictures.find_objects(line)
    objects = objects[objects[:, 0] == pictures.KINDS.index("person")]
    return (objects[:, 1:3] + objects[:, 3:5]) / 2


#NOTE: last spots are the labels
def prepare(line):
    cv2.setNumThreads(1)
    echo, valid = level(pictures.open_photo(line), line)
    spots, places = find(echo, valid), people(line)
    soft = cv2.GaussianBlur(echo, (0, 0), BLUR)
    at = np.minimum(places.astype(int), np.array(echo.shape[::-1]) - 1)
    given = np.column_stack([places, soft[at[:, 1], at[:, 0]]]).astype(np.float32).reshape(-1, 3)
    both = np.concatenate([spots, given])
    far = np.full(len(both), np.inf, np.float32)
    if len(places):
        away = np.hypot(*(both[:, None, :2] - places[None]).transpose(2, 0, 1))
        far = (away.min(axis=1) * reader.CELL).astype(np.float32)
    crops = [cut(echo, valid, x, y) for x, y, _ in both]
    return (np.array(crops, np.int8).reshape(-1, ROWS, COLUMNS), both, far,
            np.arange(len(both)) >= len(spots))


#NOTE: spread over each recording
def thin(lines, most=PER_RECORDING):
    groups = defaultdict(list)
    for line in lines:
        groups[line["recording"], pictures.has_person(line)].append(line)
    return [group[i] for group in groups.values()
            for i in np.unique(np.linspace(0, len(group) - 1, min(most, len(group))).astype(int))]


def save(source, split, out, workers, empty, most):
    lines = thin(pictures.load(split, source), most)
    some = [line for line in lines if not pictures.has_person(line)]
    #NOTE: enough empty ones
    keep = {line["file"] for line in some[::max(1, len(some) // empty)]} if some else set()
    lines = [line for line in lines if pictures.has_person(line) or line["file"] in keep]
    with ProcessPoolExecutor(workers) as pool:
        made = list(pool.map(prepare, lines, chunksize=8))
    crops, both, far, given = (np.concatenate(part) for part in zip(*made))
    owner = np.repeat(np.arange(len(made)), [len(one[0]) for one in made])
    np.savez(out / f"{source}_{split}.npz", crops=crops, spots=both, far=far, given=given,
             owner=owner, recording=np.array([line["recording"] for line in lines]),
             person=np.array([pictures.has_person(line) for line in lines]))
    print(f"{source} {split}: {len(lines)} pictures, {len(crops)} cut-outs", flush=True)


def main(arguments=None):
    parser = argparse.ArgumentParser(description="Cut out every bright spot for the checker")
    parser.add_argument("sets", nargs="+", help="such as uatd:train or diver_sonar:val")
    parser.add_argument("--out", type=Path, default=Path("data/library/spots"))
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--empty", type=int, default=1000, help="pictures without a person")
    parser.add_argument("--most", type=int, default=PER_RECORDING,
                        help="pictures per recording, with and without a person")
    args = parser.parse_args(arguments)
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.sets:
        source, split = name.split(":")
        save(source, split, args.out, args.workers, args.empty, args.most)


if __name__ == "__main__":
    main()
