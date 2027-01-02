import argparse
import copy
import csv
import math
import subprocess
import sys
import time
from pathlib import Path

import torch

from hydrosearch.lab.sonar_net import network, pictures, targets
from hydrosearch.lab.sonar_net.losses import loss
from hydrosearch.lab.sonar_net.score import average_and_worst, by_recording, cutoff, score
from hydrosearch.lab.train import rate_at

LEAST_FREE = 1.5        #NOTE: GB
HOT, COOL = (78, 90), (62, 70)      #NOTE: graphics, processor
COLUMNS = ("epoch", "heat", "box", "found", "false", "min_score", "average", "worst", "seconds")


#NOTE: stops a freeze
def check_memory():
    lines = dict(line.split(":") for line in Path("/proc/meminfo").read_text().splitlines())
    free = int(lines["MemAvailable"].split()[0]) / 1e6
    if free < LEAST_FREE:
        raise SystemExit(f"only {free:.1f} GB of memory left, so training stopped. "
                         "Close programs and use --resume.")


def temperatures():
    asked = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"],
                           check=False, capture_output=True, text=True)
    graphics = int(asked.stdout) if asked.stdout.strip().isdigit() else 0
    zones = [zone for zone in Path("/sys/class/thermal").glob("thermal_zone*")
             if (zone / "type").read_text().strip() == "x86_pkg_temp"]
    return graphics, max((int((zone / "temp").read_text()) // 1000 for zone in zones), default=0)


#NOTE: protects the computer
def cool_down():
    graphics, processor = temperatures()
    if graphics < HOT[0] and processor < HOT[1]:
        return
    print(f"graphics {graphics} C, processor {processor} C: pausing", flush=True)
    while graphics > COOL[0] or processor > COOL[1]:
        time.sleep(5)
        graphics, processor = temperatures()


def guard(step, device):
    if step % 20 == 0:
        check_memory()
        if device == "cuda":
            cool_down()


def build_optimizer(net, rate):
    #NOTE: filters only
    filters = [p for p in net.parameters() if p.ndim > 1]
    others = [p for p in net.parameters() if p.ndim <= 1]
    return torch.optim.AdamW([{"params": filters, "weight_decay": 0.05},
                              {"params": others, "weight_decay": 0}], lr=rate)


def run(net, made, known, device):
    with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
        return net(made, known)


@torch.no_grad()
def follow(average, net, step):
    keep = 0.999 * (1 - math.exp(-step / 200))
    for slow, fast in zip(average.parameters(), net.parameters()):
        slow.lerp_(fast, 1 - keep)


def train_epoch(net, average, optimizer, loader, step, steps, rate, device):
    net.train()
    sums = [0.0, 0.0]
    for made, objects, known, _ in loader:
        for group in optimizer.param_groups:
            group["lr"] = rate_at(step, steps, len(loader), rate)
        aim = targets.batch(objects)
        aim = targets.Targets(*(part.to(device) for part in vars(aim).values()))
        total, parts = loss(*run(net, made.to(device), known.to(device), device), aim)
        if not torch.isfinite(total):
            raise SystemExit("the loss is no longer a number. Lower --rate and start again.")
        optimizer.zero_grad()
        total.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 10)
        optimizer.step()
        step += 1
        follow(average, net, step)
        sums = [a + b.item() for a, b in zip(sums, parts)]
        guard(step, device)
        if step % 20 == 0 and sys.stdout.isatty():
            done = (step - 1) % len(loader) + 1
            print(f"step {done} of {len(loader)}, {done / len(loader):.0%}  ", end="\r")
    return [value / len(loader) for value in sums], step


#NOTE: x, y, w, h
def people(objects):
    boxes = objects[objects[:, 0] == pictures.KINDS.index("person"), 1:].clone()
    boxes[:, 2:] -= boxes[:, :2]
    return boxes.numpy()


@torch.no_grad()
def look(net, lines, batch, workers, device):
    net.eval()
    seen = []
    loader = pictures.loader(pictures.Pictures(lines, training=False),
                             pictures.InOrder(lines, batch), workers)
    for step, (made, objects, known, numbers) in enumerate(loader):
        guard(step, device)
        made = made.to(device)
        found = network.find(*run(net, made, known.to(device), device), made)
        seen += [(lines[n]["recording"], people(some), boxes)
                 for n, some, boxes in zip(numbers, objects, found)]
    return seen


def measure(net, lines, batch, workers, device):
    seen = look(net, lines, batch, workers, device)
    least = cutoff(seen)
    row = score(seen, least)
    average, worst = average_and_worst(by_recording(seen, least))
    return {"found": row["found"], "false": row["false"], "min_score": least,
            "average": average, "worst": worst}


def save(path, content):
    half = path.with_name(path.name + ".new")
    torch.save(content, half)
    half.replace(path)


def main(arguments=None):
    parser = argparse.ArgumentParser(description="Train our own sonar network on UATD")
    parser.add_argument("--out", type=Path, required=True, help="where to save")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--rate", type=float, default=0.0003, help="top learning rate")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--pictures", type=int, help="pictures in one epoch. Default: all")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, default=1, help="use one picture in this many")
    parser.add_argument("--no-settings", action="store_true",
                        help="hide the sonar's range, frequency and beams")
    parser.add_argument("--parts", nargs="*", default=[], choices=network.PARTS,
                        help="EchoRay parts: look along the ray, borrow YOLOX's first layers, "
                             "hide range, blur and settings")
    parser.add_argument("--more", nargs="*", default=[], metavar="set",
                        help=f"also train on these sets: {', '.join(pictures.MORE)}")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(arguments)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    last = args.out / "last.pt"
    if last.exists() and not args.resume:
        parser.error(f"{args.out} holds an earlier run. Choose another --out, or --resume it.")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    train, val = (pictures.load(split)[::args.limit] for split in ("train", "val"))
    for source in args.more:
        train += pictures.load("train", source)[::args.limit]
    print(f"{len(train)} training pictures, {len(val)} val pictures, on {device}", flush=True)

    net = network.build(vars(args), ready=True).to(device)
    average = copy.deepcopy(net)
    optimizer = build_optimizer(net, args.rate)
    order = pictures.Balanced(train, args.batch, args.seed, args.pictures)
    steps, first, step = args.epochs * len(order), 1, 0
    settings = {k: v for k, v in vars(args).items() if k not in ("out", "resume", "workers")}
    def finish(epoch, heat, box, start):
        row = measure(average, val, args.batch, args.workers, device)
        row |= {"epoch": epoch, "heat": heat, "box": box, "seconds": time.time() - start}
        with open(args.out / "log.csv", "a", newline="") as file:
            csv.writer(file).writerow([round(row[name], 4) for name in COLUMNS])
        print(f"epoch {epoch}: heat {heat:.3f}, box {box:.3f}, people found {row['found']:.1%} at "
              f"{row['false']:.4f} false alarms, worst recording {row['worst']:.0%}, "
              f"{row['seconds']:.0f} s", flush=True)
        #NOTE: the last one counts
        save(args.out / f"epoch{epoch:02d}.pt", {"net": average.state_dict(), "settings": settings,
                                                 "epoch": epoch, "min_score": row["min_score"]})

    if args.resume and last.exists():
        saved = torch.load(last, map_location=device, weights_only=True)
        if saved["settings"] != settings:
            raise SystemExit(f"last.pt was made with other settings: {saved['settings']}")
        net.load_state_dict(saved["net"])
        average.load_state_dict(saved["average"])
        optimizer.load_state_dict(saved["optimizer"])
        first, step = saved["epoch"] + 1, saved["step"]
        #NOTE: stopped while scoring
        if not (args.out / f"epoch{saved['epoch']:02d}.pt").exists():
            finish(saved["epoch"], saved["heat"], saved["box"], time.time())
    else:
        with open(args.out / "log.csv", "w", newline="") as file:
            csv.writer(file).writerow(COLUMNS)

    for epoch in range(first, args.epochs + 1):
        start = time.time()
        order.epoch = epoch
        #NOTE: closed every epoch
        loader = pictures.loader(pictures.Pictures(train, True, args.seed), order, args.workers)
        (heat, box), step = train_epoch(net, average, optimizer, loader, step, steps, args.rate,
                                        device)
        del loader
        save(last, {"net": net.state_dict(), "average": average.state_dict(),
                    "optimizer": optimizer.state_dict(), "epoch": epoch, "step": step,
                    "heat": heat, "box": box, "settings": settings})
        finish(epoch, heat, box, start)
    print(f"Done. Use the last one: {args.out / f'epoch{args.epochs:02d}.pt'}")


if __name__ == "__main__":
    main()
