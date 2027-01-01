import sqlite3
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from hydrosearch.lab.sonar_net import changes
from hydrosearch.vision import reader

DATA = Path("data")
NEAR_COPIES = Path(__file__).parents[1] / "near_copies.txt"
KINDS = ("person", "ball", "circle cage", "cube", "cylinder", "metal bucket", "plane", "rov",
         "square cage", "tyre")
PEOPLE = 0.35           #NOTE: training share
SMALL_GROUP = 25        #NOTE: limits repeats
MORE = ("victims", "umdd", "basin_oculus", "tank_divers", "swimmers")
CLOSED = ("diver_sonar",)      #NOTE: never training
BODY = 0.6              #NOTE: metres each side


def load(split, source="uatd"):
    if split == "test":
        raise ValueError("the test pictures are for the final score only")
    skip = set(NEAR_COPIES.read_text().splitlines())
    db = sqlite3.connect(f"file:{DATA / 'library/library.db'}?mode=ro", uri=True)
    pictures = db.execute(
        "SELECT file, range, beams, frequency, recording FROM pictures WHERE source = ? "
        "AND split = ? AND sensor = 'sonar' AND labelled = 1 AND range > 0 ORDER BY file",
        (source, split)).fetchall()
    lines = []
    for file, reach, beams, frequency, recording in pictures:
        if file in skip:
            continue
        labels = db.execute("SELECT what, left, top, right, bottom FROM labels WHERE file = ?",
                            (file,)).fetchall()
        labels = [label for label in labels if label[0] in KINDS]
        lines.append({"file": file, "source": source, "reach": reach, "beams": beams,
                      "frequency": frequency, "recording": recording,
                      "kinds": [KINDS.index(what) for what, *_ in labels],
                      #NOTE: zero size
                      "points": any(right <= left for _, left, _, right, _ in labels),
                      "boxes": [box for _, *box in labels]})
    db.close()
    if not lines:
        raise ValueError(f"no {source} pictures in {split}")
    return lines


def has_person(line):
    return KINDS.index("person") in line["kinds"]


#NOTE: about 0 to 1
def settings(line):
    return np.array([line["reach"] / reader.FAR, line["frequency"] / 1200, line["beams"] / 1024],
                    np.float32)


class Pictures(Dataset):
    def __init__(self, lines, training, seed=0):
        if training and any(line["source"] in CLOSED for line in lines):
            raise ValueError("the lake is never for training")
        self.lines, self.training, self.seed = lines, training, seed

    def __len__(self):
        return len(self.lines)

    def __getitem__(self, key):
        epoch, number = key
        line = self.lines[number]
        photo = cv2.imread(str(DATA / line["file"]), cv2.IMREAD_UNCHANGED)
        if photo is None:
            raise FileNotFoundError(DATA / line["file"])
        steps = reader.STEPS
        if self.training:
            rng = np.random.default_rng((self.seed, epoch, number))
            half = BODY / line["reach"] if line["points"] else 0
            shares = [reader.box_to_beams(box, line["source"], half) for box in line["boxes"]]
            steps = changes.random_steps(shares, rng)
        made = reader.read(photo, line["source"], line["reach"], line["beams"], steps)
        #NOTE: kind, box
        objects = np.zeros((len(line["boxes"]), 5), np.float32)
        for row, kind, box in zip(objects, line["kinds"], line["boxes"]):
            row[0], row[1:] = kind, reader.box_to_cells(box, line["source"], line["reach"])
        return (torch.from_numpy(made), torch.from_numpy(objects),
                torch.from_numpy(settings(line)), number)


#NOTE: training order
class Balanced:
    def __init__(self, lines, batch, seed=0):
        self.batch, self.seed, self.epoch, self.count = batch, seed, 0, len(lines)
        person = np.array([has_person(line) for line in lines])
        self.people, self.others = np.flatnonzero(person), np.flatnonzero(~person)
        sizes = Counter(lines[i]["recording"] for i in self.people)
        #NOTE: rare groups more
        chance = np.array([max(sizes[lines[i]["recording"]], SMALL_GROUP) ** -0.5
                           for i in self.people])
        self.chance = chance / chance.sum()

    def __len__(self):
        return self.count // self.batch

    def __iter__(self):
        rng = np.random.default_rng((self.seed, self.epoch))
        total = len(self) * self.batch
        people = rng.choice(self.people, round(PEOPLE * total), p=self.chance)
        rest = total - len(people)
        others = rng.choice(self.others, rest, replace=rest > len(self.others))
        order = rng.permutation(np.concatenate([people, others]))
        for part in order.reshape(-1, self.batch):
            yield [(self.epoch, int(number)) for number in part]


#NOTE: file order
class InOrder:
    def __init__(self, lines, batch):
        self.count, self.batch = len(lines), batch

    def __len__(self):
        return (self.count + self.batch - 1) // self.batch

    def __iter__(self):
        for start in range(0, self.count, self.batch):
            yield [(0, i) for i in range(start, min(start + self.batch, self.count))]


def join(items):
    made, objects, known, numbers = zip(*items)
    return torch.stack(made), list(objects), torch.stack(known), list(numbers)


def one_thread(_):
    cv2.setNumThreads(1)


def loader(pictures, order, workers=6):
    #NOTE: fresh processes
    return DataLoader(pictures, batch_sampler=order, num_workers=workers, collate_fn=join,
                      worker_init_fn=one_thread, pin_memory=torch.cuda.is_available(),
                      persistent_workers=workers > 0,
                      multiprocessing_context="spawn" if workers else None)
