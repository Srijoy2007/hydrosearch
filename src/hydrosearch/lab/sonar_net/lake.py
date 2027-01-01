import argparse
from pathlib import Path

import numpy as np
import torch

from hydrosearch.lab.lake import MAX_FALSE, THRESHOLDS, best, count
from hydrosearch.lab.sonar_net import network, pictures
from hydrosearch.lab.sonar_net.train import look


def load_net(path, device):
    saved = torch.load(path, map_location=device, weights_only=True)
    net = network.build(saved["settings"]).to(device)
    net.load_state_dict(saved["net"])
    return net, saved


#NOTE: found, false
def add_up(seen, points):
    return sum(count(boxes, point) for (_, _, boxes), point in zip(seen, points))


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
    parser.add_argument("model", type=Path, help="best.pt")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args(arguments)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    net, saved = load_net(args.model, device)
    #NOTE: day 1
    lines = pictures.load("val", "diver_sonar")
    seen = look(net, lines, args.batch, args.workers, device)
    points = [truth[0, :2] for _, truth, _ in seen]
    real, check = add_up(seen, points), add_up(seen, swap(points))

    total = len(seen)
    print(f"epoch {saved['epoch']}, {total} lake pictures, at most {MAX_FALSE} false alarms each")
    show("divers found", real, best(real, total), total)
    show("wrong picture's diver", check, best(check, total), total)
    show("any score", real, 0, total)
    #NOTE: UATD threshold
    row = int(np.searchsorted(THRESHOLDS, saved["min_score"]))
    show("at the UATD score", real, min(row, len(THRESHOLDS) - 1), total)


if __name__ == "__main__":
    main()
