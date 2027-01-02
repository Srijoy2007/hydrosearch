import argparse
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from hydrosearch.lab.sonar_net import pictures, spots
from hydrosearch.vision.follow import Follower, lead
from hydrosearch.vision.reader import CELL

FOUND, HIDDEN = 1.0, 1.5        #NOTE: metres
LIMITS = (0.1, 0.02)            #NOTE: false alarms per picture


#NOTE: seconds or nanoseconds
def clock(line):
    value = float(line["file"].split("/")[-1].rsplit(".", 1)[0])
    return value / 1e9 if value > 1e15 else value


#NOTE: lead, right, lead without the person
def watch(lines):
    cv2.setNumThreads(1)
    follower, seen = Follower(), []
    for line in lines:
        echo, valid = spots.level(pictures.open_photo(line), line)
        found = follower(echo, valid, clock(line))
        if found is None:
            seen.append((-np.inf, False, -np.inf))
            continue
        far = np.hypot(*(found[:, :2] - spots.people(line)[0]).T) * CELL
        seen.append((lead(found), far[0] < FOUND, lead(found[far >= HIDDEN])))
    return seen


#NOTE: limit from hidden people
def summary(seen, names, limit):
    leads, right, hidden = (np.array(part) for part in zip(*seen))
    least = np.sort(hidden)[::-1][int(limit * len(hidden))]
    found = right & (leads > least)
    rows = {name: float(found[names == name].mean()) for name in sorted(set(names))}
    return float(found.mean()), float((~right & (leads > least)).mean()), rows


def main(arguments=None):
    parser = argparse.ArgumentParser(description="Score following a moving person, no network")
    parser.add_argument("set", help="diver_sonar:val or umdd:train")
    parser.add_argument("--most", type=int, default=9999, help="pictures per recording")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args(arguments)
    source, split = args.set.split(":")
    groups = {}
    for line in sorted(pictures.load(split, source), key=clock):
        if pictures.has_person(line):
            groups.setdefault(line["recording"], []).append(line)
    groups = {name: lines[:args.most] for name, lines in groups.items()}
    with ProcessPoolExecutor(args.workers) as pool:
        parts = list(pool.map(watch, groups.values()))
    seen = [one for part in parts for one in part]
    names = np.repeat(list(groups), [len(part) for part in parts])
    print(f"{args.set}: {len(seen)} pictures, {len(groups)} recordings. Moving people only.")
    for limit in LIMITS:
        found, false, rows = summary(seen, names, limit)
        print(f"alarm in {limit:.0%} of pictures with the person hidden: found {found:.1%}, wrong "
              f"place {false:.1%}, worst recording {min(rows.values()):.0%}")


if __name__ == "__main__":
    main()
