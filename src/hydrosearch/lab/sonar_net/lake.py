import argparse
from pathlib import Path

import numpy as np
import torch

from hydrosearch.lab.lake import MAX_FALSE, THRESHOLDS, best, count
from hydrosearch.lab.sonar_net import network, pictures
from hydrosearch.lab.sonar_net.train import guard, look, people, run
from hydrosearch.vision.movement import SAME, Movement, join, middles


def load_net(path, device):
    saved = torch.load(path, map_location=device, weights_only=True)
    net = network.build(saved["settings"]).to(device)
    net.load_state_dict(saved["net"])
    return net, saved


#NOTE: middle within 1 metre
def count_near(boxes, point):
    near, rows = np.hypot(*(middles(boxes) - point).T) < SAME, []
    for min_score in THRESHOLDS:
        kept = boxes[:, 4] >= min_score
        found = int((near & kept).any())
        rows.append((found, int(kept.sum()) - found))
    return np.array(rows)


#NOTE: found, false
def add_up(seen, points, rule=count):
    return sum(rule(boxes, point) for (_, _, boxes), point in zip(seen, points))


#NOTE: one sonar per recording
@torch.no_grad()
def look_at_movement(net, lines, batch, workers, device):
    net.eval()
    raw, joined, cues = [], [], {}
    loader = pictures.loader(pictures.Pictures(lines, training=False),
                             pictures.InOrder(lines, batch), workers)
    for step, (made, objects, known, numbers) in enumerate(loader):
        guard(step, device)
        known = known.to(device)
        plain = made.to(device)
        boxes = network.find(*run(net, plain, known, device), plain)
        moved = [cues.setdefault(lines[n]["recording"], Movement())(one.numpy())
                 for n, one in zip(numbers, made)]
        ready = [i for i, one in enumerate(moved) if one is not None]
        extra = [np.zeros((0, 5), np.float32)] * len(moved)
        if ready:
            some = torch.from_numpy(np.stack([moved[i] for i in ready])).to(device)
            for i, one in zip(ready, network.find(*run(net, some, known[ready], device), some)):
                extra[i] = one
        for n, truth, one, more in zip(numbers, objects, boxes, extra):
            name = lines[n]["recording"]
            raw.append((name, people(truth), one))
            joined.append((name, people(truth), join(one, more)))
    return raw, joined


#NOTE: chance level
def swap(points):
    half = len(points) // 2
    return points[half:] + points[:half]


def show(name, counts, row, total):
    if row is None:
        print(f"{name}: too many false alarms at every threshold")
        return
    found, false = counts[row]
    print(f"{name}: {found / total:.2%} ({found} of {total}) at {false / total:.3f} false alarms "
          f"each, score {THRESHOLDS[row]}")


def main(arguments=None):
    parser = argparse.ArgumentParser(description="Try our sonar network on lake day 1")
    parser.add_argument("model", type=Path, help="the last epoch of a run")
    parser.add_argument("--movement", action="store_true",
                        help="also use what moved. Only for a sonar that stands still")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args(arguments)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    net, saved = load_net(args.model, device)
    #NOTE: day 1
    lines = pictures.load("val", "diver_sonar")
    if args.movement:
        _, seen = look_at_movement(net, lines, args.batch, args.workers, device)
    else:
        seen = look(net, lines, args.batch, args.workers, device)
    points = [truth[0, :2] for _, truth, _ in seen]
    real, check = add_up(seen, points), add_up(seen, swap(points))

    total = len(seen)
    print(f"epoch {saved['epoch']}, {total} lake pictures, at most {MAX_FALSE} false alarms each")
    show("divers found", real, best(real, total), total)
    show("wrong picture's diver", check, best(check, total), total)
    near, chance = (add_up(seen, some, count_near) for some in (points, swap(points)))
    show("within 1 metre", near, best(near, total), total)
    show("within 1 metre, wrong picture", chance, best(chance, total), total)
    show("any score", real, 0, total)
    #NOTE: UATD threshold
    row = int(np.searchsorted(THRESHOLDS, saved["min_score"]))
    show("at the UATD score", real, min(row, len(THRESHOLDS) - 1), total)


if __name__ == "__main__":
    main()
