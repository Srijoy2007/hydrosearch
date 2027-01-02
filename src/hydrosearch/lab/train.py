"""Teach YOLOX-Nano to find people underwater, starting from the ready-made model.

    uv sync --extra dev --extra train                # once, about 6 GB
    python -m hydrosearch.lab.train
    python -m hydrosearch.lab.train --resume         # carry on after a stop

After every epoch (one pass over the photos) it is scored on the val photos, underwater and on land.
The model with the best average of the two is kept as best.onnx. It never opens the test photos.

Everyday photos from data/land are mixed in, half of them made to look underwater. Without them the
model forgets what a clothed person close to the camera looks like. --no-land leaves them out.

The drowning photos have no licence, so don't publish a model that learned from them.
--no-drowning leaves them out.

--sonar trains a separate model on UATD's sonar pictures instead, and scores it on another recording
session. Give it its own --out folder:

    python -m hydrosearch.lab.train --sonar --out runs/sonar
"""
import argparse
import copy
import csv
import json
import math
import sqlite3
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from hydrosearch.data.fetch import get
from hydrosearch.lab.tune import MAX_FALSE, choose, score, to_pixels
from hydrosearch.lab.yolox.yolo_head import YOLOXHead
from hydrosearch.lab.yolox.yolo_pafpn import YOLOPAFPN
from hydrosearch.lab.yolox.yolox import YOLOX
from hydrosearch.vision import sonar
from hydrosearch.vision.detect import YoloDetector, decode_yolox, letterbox
from hydrosearch.vision.simulate import degrade

DATA = Path("data")
READY, LAND = DATA / "ready", DATA / "land"
NOT_EMPTY = Path(__file__).with_name("not_empty.txt")
NEAR_COPIES = Path(__file__).with_name("near_copies.txt")
SIZE = 416              # the network sees 416 x 416 pixels, as it will on the robot
MOST_PEOPLE = 20        # room for this many people in one photo
# A new model gives low scores, even to real people. With 0.05 as the lowest threshold, most sonar
# epochs never got near the false-alarm limit, so they were not compared fairly.
LOWEST_SCORE = 0.002
THRESHOLDS = [LOWEST_SCORE, 0.005, *np.arange(0.01, 0.95, 0.01).round(2).tolist()]
GREY = (114, 114, 114)


# ---------- photos ----------

def read_index(folder, split):
    """Index lines of one split, each with the full path of its photo."""
    lines = [json.loads(text) for text in (folder / "index.jsonl").read_text().splitlines()]
    return [{**x, "path": str(folder / x["file"])} for x in lines if x["split"] == split]


def load_index(split, with_drowning):
    """The underwater photos to use, without the ones wrongly labelled "nobody"."""
    if split == "test":
        raise ValueError("the test photos are for the final score only")
    skip = {line for line in NOT_EMPTY.read_text().splitlines() if not line.startswith("#")}
    return [x for x in read_index(READY, split) if x["file"] not in skip
            and (with_drowning or x["source"] != "drowning")]


def load_sonar(split):
    """UATD's sonar pictures, listed in the database that data/library.py makes."""
    if split == "test":
        raise ValueError("the test pictures are for the final score only")
    skip = set(NEAR_COPIES.read_text().splitlines())
    db = sqlite3.connect(DATA / "library/library.db")
    files = db.execute("SELECT file FROM pictures WHERE source = 'uatd' AND split = ? "
                       "ORDER BY file", (split,)).fetchall()
    lines = []
    for (file,) in files:
        if file in skip:    #NOTE: near-copy
            continue
        boxes = db.execute("SELECT left, top, right, bottom FROM labels "
                           "WHERE file = ? AND what = 'person'", (file,)).fetchall()
        lines.append({"path": str(DATA / file), "source": "sonar", "boxes": boxes})
    db.close()
    return lines


def open_picture(line):
    """Read a picture. Boxes are shares of the picture, so they still fit after a resize."""
    photo = cv2.imread(line["path"])
    return sonar.prepare(photo) if line["source"] == "sonar" else photo


def move(photo, boxes, rng, size=SIZE):
    """Randomly mirror, zoom and shift a photo, and move its boxes the same way."""
    h, w = photo.shape[:2]
    if rng.random() < 0.5:
        photo = photo[:, ::-1]
        boxes = boxes * [-1, 1, 1, 1] + [w, 0, 0, 0]     # new left = w - old left - width
        boxes[:, 0] -= boxes[:, 2]
    zoom = size / max(h, w) * rng.uniform(0.6, 1.6)
    # Put the photo's middle near the square's middle, up to a quarter of the square away.
    left, top = size / 2 - np.array([w, h]) * zoom / 2 + rng.uniform(-size / 4, size / 4, 2)
    square = cv2.warpAffine(photo, np.array([[zoom, 0, left], [0, zoom, top]]), (size, size),
                            flags=cv2.INTER_LINEAR, borderValue=GREY)
    corners = np.column_stack([boxes[:, :2], boxes[:, :2] + boxes[:, 2:]]) * zoom
    corners = np.clip(corners + [left, top, left, top], 0, size)
    boxes = np.column_stack([corners[:, :2], corners[:, 2:] - corners[:, :2]])
    # A person cut off by the edge keeps a box around what is left. Dropping it would teach
    # the model that an arm or a leg is nobody.
    return square, boxes[(boxes[:, 2:] > 4).all(axis=1)]


def recolour(photo, rng):
    """Random brightness, contrast and colour, because every stretch of water looks different."""
    photo = photo.astype(np.float32) * rng.uniform(0.75, 1.25, 3).astype(np.float32)
    middle = photo.mean()
    photo = (photo - middle) * rng.uniform(0.6, 1.3) + middle * rng.uniform(0.6, 1.3)
    return np.clip(photo, 0, 255).astype(np.uint8)


class Photos(Dataset):
    def __init__(self, lines, seed=0, size=SIZE):
        self.lines, self.seed, self.size = lines, seed, size

    def __len__(self):
        return len(self.lines)

    def __getitem__(self, key):
        epoch, number = key
        rng = np.random.default_rng((self.seed, epoch, number))   # repeatable, new every epoch
        line = self.lines[number]
        photo = open_picture(line)
        boxes = to_pixels(line["boxes"], photo.shape).astype(np.float64)
        if line["source"] == "land" and rng.random() < 0.5:
            photo = degrade(photo, depth=rng.uniform(1, 8), distance=rng.uniform(0.5, 3),
                            murk=rng.uniform(0.05, 0.5), seed=int(rng.integers(1 << 30)))
        photo, boxes = move(recolour(photo, rng), boxes, rng, self.size)   # plain grey padding
        # YOLOX wants one row per person: class, middle x, middle y, width, height.
        target = np.zeros((MOST_PEOPLE, 5), np.float32)
        boxes = boxes[:MOST_PEOPLE]
        target[:len(boxes), 1:3] = boxes[:, :2] + boxes[:, 2:] / 2
        target[:len(boxes), 3:] = boxes[:, 2:]
        return torch.from_numpy(photo.transpose(2, 0, 1).copy()), torch.from_numpy(target)


class Shuffled:
    """The order of the photos: different in every epoch, and the same on every run."""

    def __init__(self, count, batch, seed=0):
        self.count, self.batch, self.seed, self.epoch = count, batch, seed, 0

    def __len__(self):
        return self.count // self.batch

    def __iter__(self):
        order = np.random.default_rng((self.seed, self.epoch)).permutation(self.count)
        for i in range(len(self)):
            yield [(self.epoch, int(n)) for n in order[i * self.batch:(i + 1) * self.batch]]


# ---------- model ----------

def build_model():
    """YOLOX-Nano with one class, starting from the ready-made weights."""
    channels = [256, 512, 1024]
    model = YOLOX(YOLOPAFPN(0.33, 0.25, in_channels=channels, depthwise=True),
                  YOLOXHead(1, 0.25, in_channels=channels, depthwise=True))
    for part in model.modules():
        if isinstance(part, torch.nn.BatchNorm2d):
            part.eps, part.momentum = 1e-3, 0.03
    ready = torch.load(get("yolox_nano_weights"), map_location="cpu", weights_only=True)["model"]
    for name in ready:
        if "cls_preds" in name:
            ready[name] = ready[name][:1]   # keep the first of 80 classes, which is "person"
    model.load_state_dict(ready)
    model.head.decode_in_inference = False   # our own decode_yolox does that
    return model


def build_optimizer(model, rate):
    """Weight decay pulls numbers towards zero. It suits the filters, not the offsets."""
    filters = [p for p in model.parameters() if p.ndim > 1]
    others = [p for p in model.parameters() if p.ndim <= 1]
    return torch.optim.SGD([{"params": filters, "weight_decay": 5e-4}, {"params": others}],
                           lr=rate, momentum=0.9, nesterov=True)


def rate_at(step, steps, warmup, top):
    """Learning rate: climb for a short while, then fall smoothly to a twentieth."""
    if step < warmup:
        return top * (step + 1) / warmup
    done = (step - warmup) / max(1, steps - warmup)
    return top * (0.05 + 0.95 * (1 + math.cos(math.pi * done)) / 2)


class TorchDetector(YoloDetector):
    """The model being trained, giving boxes exactly as YoloDetector does."""

    def __init__(self, model, device, size=SIZE):
        self.model, self.device = model.eval(), device
        self.size, self.min_score, self.person_class = size, LOWEST_SCORE, 0

    @torch.no_grad()
    def many(self, photos):
        """Boxes for several photos at once, which is much faster than one by one."""
        squares, ratios = zip(*(letterbox(photo, self.size) for photo in photos))
        batch = torch.from_numpy(np.stack(squares).transpose(0, 3, 1, 2).copy())
        outs = self.model(batch.to(self.device).float()).cpu().numpy()
        return [self.read(out, decode_yolox, ratio) for out, ratio in zip(outs, ratios)]


def evaluate(detector, lines):
    """People found at no more than MAX_FALSE false alarms per photo, raw view."""
    photos = []
    for i in range(0, len(lines), 32):
        some = lines[i:i + 32]
        pictures = [open_picture(line) for line in some]
        for line, picture, found in zip(some, pictures, detector.many(pictures)):
            photos.append((to_pixels(line["boxes"], picture.shape), found, []))
    return choose(score(photos, [], THRESHOLDS), "raw", MAX_FALSE)


def export(model, path, size=SIZE):
    model = copy.deepcopy(model).cpu().eval()
    torch.onnx.export(model, torch.zeros(1, 3, size, size), str(path), opset_version=11,
                      input_names=["images"], output_names=["output"], dynamo=False)


# ---------- training ----------

def train_epoch(model, average, optimizer, loader, step, steps, warmup, rate, device):
    model.train()
    total = 0.0
    for photos, targets in loader:
        for group in optimizer.param_groups:
            group["lr"] = rate_at(step, steps, warmup, rate)
        photos = photos.to(device, non_blocking=True).float()
        targets = targets.to(device, non_blocking=True)
        # Half-precision numbers make the big part faster. The loss needs full precision.
        with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            features = model.backbone(photos)
        loss = model.head([f.float() for f in features], targets, photos)[0]
        if not torch.isfinite(loss):
            raise SystemExit("the loss is no longer a number. Lower --rate and start again.")
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10)
        optimizer.step()
        total += loss.item()
        step += 1
        # The average of recent models is steadier than any one of them.
        keep = 0.999 * (1 - math.exp(-step / 200))
        with torch.no_grad():
            for slow, fast in zip(average.state_dict().values(), model.state_dict().values()):
                if slow.is_floating_point():
                    slow.mul_(keep).add_(fast, alpha=1 - keep)
                else:
                    slow.copy_(fast)
    return total / len(loader), step


def main():
    parser = argparse.ArgumentParser(description="Train YOLOX-Nano on underwater photos")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--rate", type=float, default=0.005, help="top learning rate")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0, help="use only this many photos")
    parser.add_argument("--no-drowning", action="store_true",
                        help="leave out the photos that have no licence")
    parser.add_argument("--no-land", action="store_true", help="leave out the everyday photos")
    parser.add_argument("--out", type=Path, default=Path("runs/train"), help="where to save")
    parser.add_argument("--sonar", action="store_true",
                        help="train on sonar pictures instead of photos")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed",type=int,default=0)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    if args.sonar:
        size = sonar.SIZE
        train, vals = load_sonar("train"), {"sonar": load_sonar("val")}
    else:
        size = SIZE
        train, val = (load_index(split, not args.no_drowning) for split in ("train", "val"))
        vals = {"water": val}
        if not args.no_land:
            train, vals["land"] = train + read_index(LAND, "train"), read_index(LAND, "val")
    if args.limit:
        train = train[::len(train) // args.limit + 1]
        vals = {name: v[::len(v) // args.limit + 1] for name, v in vals.items()}
    counts = {name: len(lines) for name, lines in vals.items()}
    print(f"{len(train)} training photos, val {counts}, on {device}")

    out = args.out
    if (out / "last.pt").exists() and not args.resume:
        parser.error(f"{out} holds an earlier run. Choose another --out, or --resume it.")
    out.mkdir(parents=True, exist_ok=True)
    model = build_model().to(device)
    average = copy.deepcopy(model).eval()
    optimizer = build_optimizer(model, args.rate)
    order = Shuffled(len(train), args.batch,args.seed)
    # NOTE: OpenCV can freeze in copied processes, so each worker starts from scratch.
    loader = DataLoader(Photos(train, args.seed, size), batch_sampler=order,
                        num_workers=args.workers,
                        pin_memory=device == "cuda", persistent_workers=args.workers > 0,
                        multiprocessing_context="spawn" if args.workers else None)
    steps, first, step, best = args.epochs * len(order), 1, 0, -1.0
    settings = {k: v for k, v in vars(args).items() if k not in ("resume", "workers", "out")}

    if args.resume:
        saved = torch.load(out / "last.pt", map_location=device, weights_only=True)
        if saved["settings"] != settings:
            raise SystemExit(f"last.pt was made with other settings: {saved['settings']}")
        model.load_state_dict(saved["model"])
        average.load_state_dict(saved["average"])
        optimizer.load_state_dict(saved["optimizer"])
        first, step, best = saved["epoch"] + 1, saved["step"], saved["best"]
    else:
        columns = [f"{name}_{what}" for name in vals for what in ("found", "false", "min_score")]
        with open(out / "log.csv", "w", newline="") as file:
            csv.writer(file).writerow(["epoch", "loss", *columns, "seconds"])

    def measure(epoch, loss, start):
        """Score the averaged model, log it, and return the average of people found."""
        detector = TorchDetector(average, device, size)
        rows = {name: evaluate(detector, lines) for name, lines in vals.items()}
        seconds = time.time() - start
        numbers = [round(row[what], 4) for row in rows.values()
                   for what in ("recall", "false_per_frame", "min_score")]
        with open(out / "log.csv", "a", newline="") as file:
            csv.writer(file).writerow([epoch, f"{loss:.3f}", *numbers, f"{seconds:.0f}"])
        found = ", ".join(f"{name} {row['recall']:.1%}" for name, row in rows.items())
        print(f"epoch {epoch}: loss {loss:.2f}, people found: {found}, {seconds:.0f} s", flush=True)
        # NOTE: a plain float. A NumPy number in last.pt would stop --resume from reading it.
        return float(sum(row["recall"] for row in rows.values()) / len(rows))

    if not args.resume:   # the ready-made model, measured the same way
        best = measure(0, float("nan"), time.time())
        export(average, out / "best.onnx", size)

    for epoch in range(first, args.epochs + 1):
        start = time.time()
        order.epoch = epoch
        loss, step = train_epoch(model, average, optimizer, loader, step, steps, len(order),
                                 args.rate, device)
        found = measure(epoch, loss, start)
        if found > best:
            best = found
            export(average, out / "best.onnx", size)
        half = out / "last.pt.new"   # swapped in when complete, so a stop can't spoil it
        torch.save({"model": model.state_dict(), "average": average.state_dict(),
                    "optimizer": optimizer.state_dict(), "epoch": epoch, "step": step,
                    "best": best, "settings": settings}, half)
        half.replace(out / "last.pt")
    print(f"best average: {best:.1%} of people found. Saved as {out / 'best.onnx'}")


if __name__ == "__main__":
    main()
