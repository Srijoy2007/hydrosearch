import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from hydrosearch.lab.sonar_net import spots
from hydrosearch.lab.sonar_net.pictures import STILL
from hydrosearch.lab.sonar_net.train import guard, save

FOLDS = {"uatd": ("uatd",), "victims": ("victims",), "umdd": ("umdd",),
         "basin": ("basin_oculus",), "blueview": ("tank_divers", "swimmers")}
NEAR, CLEAR = 0.7, 1.3      #NOTE: metres, between is ignored
FOUND = 1.0                 #NOTE: metres
MAX_FALSE = 0.1             #NOTE: per picture
STEPS, BATCH, RATE = 2500, 256, 0.001


class Checker(nn.Module):
    def __init__(self, widths=(24, 48, 96, 128), use_strength=True):
        super().__init__()
        layers, before = [], 2
        for width in widths:
            #NOTE: each halves the size
            layers += [nn.Conv2d(before, width, 5 if before == 2 else 3, stride=2,
                                 padding=2 if before == 2 else 1, bias=False),
                       nn.GroupNorm(8, width), nn.GELU(),
                       nn.Conv2d(width, width, 3, padding=1, bias=False),
                       nn.GroupNorm(8, width), nn.GELU()]
            before = width
        self.look, self.use_strength = nn.Sequential(*layers), use_strength
        self.decide = nn.Sequential(nn.Dropout(0.3), nn.Linear(2 * before + 1, 64), nn.GELU(),
                                    nn.Dropout(0.3), nn.Linear(64, 1))

    #NOTE: gap to the brightest
    def forward(self, crops, gap):
        seen = self.look(crops)
        gap = gap[:, None] * self.use_strength
        return self.decide(torch.cat([seen.mean((2, 3)), seen.amax((2, 3)), gap], 1))[:, 0]


def as_input(crops):
    valid = (crops != spots.OUTSIDE).float()
    return torch.stack([crops.float() / spots.SCALE / 3 * valid, valid], 1)


def load(source, split, folder):
    made = dict(np.load(folder / f"{source}_{split}.npz"))
    made["source"] = np.full(len(made["recording"]), source)
    return made


def join(sets):
    first = np.cumsum([0] + [len(one["recording"]) for one in sets])
    made = {key: np.concatenate([one[key] for one in sets]) for key in sets[0] if key != "owner"}
    made["owner"] = np.concatenate([one["owner"] + n for one, n in zip(sets, first)])
    return made


def gaps(made):
    strength, best = made["spots"][:, 2], np.full(len(made["recording"]), -np.inf)
    own = ~made["given"]
    np.maximum.at(best, made["owner"][own], strength[own])
    return (np.clip(strength - best[made["owner"]], -6, 1) / 3).astype(np.float32)


#NOTE: still sets half, rare recordings more
def chances(made, chosen):
    owner = made["owner"][chosen]
    source, recording = made["source"][owner], made["recording"][owner]
    _, where, sizes = np.unique(recording, return_inverse=True, return_counts=True)
    chance = sizes[where] ** -0.5
    names = set(source)
    for name in names:
        alike = sum((other in STILL) == (name in STILL) for other in names)
        chance[source == name] /= chance[source == name].sum() * alike
    return torch.from_numpy(chance / chance.sum())


#NOTE: on the graphics card
def change(crops, gap):
    count, device = len(crops), crops.device
    turn = (torch.rand(count, device=device) - 0.5) * 0.7
    size = torch.exp((torch.rand(count, device=device) - 0.5) * 0.4)
    flip = torch.where(torch.rand(count, device=device) < 0.5, -1.0, 1.0)
    move = (torch.rand(count, 2, device=device) - 0.5) * 0.16
    wide = spots.ROWS / spots.COLUMNS
    place = torch.stack([
        torch.stack([size * turn.cos() * flip, -size * turn.sin() * wide, move[:, 0]], 1),
        torch.stack([size * turn.sin() * flip / wide, size * turn.cos(), move[:, 1]], 1)], 1)
    moved = F.grid_sample(crops, F.affine_grid(place, crops.shape, align_corners=False),
                          align_corners=False)
    echo, valid = moved[:, :1], (moved[:, 1:] > 0.5).float()
    strength = torch.exp((torch.rand(count, 1, 1, 1, device=device) - 0.5) * 1.0)
    speckle = torch.randn_like(echo) * torch.rand(count, 1, 1, 1, device=device) * 0.35
    blur = F.avg_pool2d(echo, 3, 1, 1)
    some = (torch.rand(count, 1, 1, 1, device=device) < 0.3).float()
    echo = (echo * (1 - some) + blur * some) * strength + speckle
    return torch.cat([echo * valid, valid], 1), gap + torch.randn_like(gap) * 0.2


def draw(total, pick):
    dice = torch.rand(BATCH // 2, dtype=total.dtype, device=total.device, generator=pick)
    return torch.searchsorted(total, dice * total[-1]).clamp(max=len(total) - 1)


def fit(made, device, seed=0, steps=STEPS, use_strength=True):
    torch.manual_seed(seed)
    net = Checker(use_strength=use_strength).to(device)
    slow = torch.optim.swa_utils.AveragedModel(
        net, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.995))
    optimizer = torch.optim.AdamW(net.parameters(), lr=RATE, weight_decay=0.05)
    rates = torch.optim.lr_scheduler.OneCycleLR(optimizer, RATE, total_steps=steps, pct_start=0.1)
    crops, gap = (torch.from_numpy(part).to(device) for part in (made["crops"], gaps(made)))
    yes = np.flatnonzero(made["far"] < NEAR)
    no = np.flatnonzero((made["far"] > CLEAR) & ~made["given"])
    sides = [(torch.from_numpy(part).to(device), chances(made, part).cumsum(0).to(device))
             for part in (yes, no)]
    pick = torch.Generator(device).manual_seed(seed)
    aim = torch.cat([torch.ones(BATCH // 2), torch.zeros(BATCH // 2)]).to(device)
    for step in range(steps):
        chosen = torch.cat([part[draw(total, pick)] for part, total in sides])
        some, hint = change(as_input(crops[chosen]), gap[chosen])
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            said = net(some, hint)
        wrong = F.binary_cross_entropy_with_logits(said.float(), aim * 0.9 + 0.05)
        optimizer.zero_grad()
        wrong.backward()
        optimizer.step()
        rates.step()
        slow.update_parameters(net)
        if step % 250 == 0:
            guard(step, device)
    return slow.module.eval()


@torch.no_grad()
def judge(net, made, device):
    crops, gap, scores = torch.from_numpy(made["crops"]), torch.from_numpy(gaps(made)), []
    for start in range(0, len(crops), 1024):
        part = slice(start, start + 1024)
        scores.append(net(as_input(crops[part].to(device)), gap[part].to(device)).cpu())
    return torch.cat(scores).numpy()


#NOTE: same false alarms for every method
def rate(made, scores, max_false=MAX_FALSE):
    own, person = ~made["given"], np.flatnonzero(made["person"])
    owner, near = made["owner"][own], made["far"][own] < FOUND
    scores, count = scores[own], len(made["recording"])
    best = np.full(count, -np.inf)
    np.maximum.at(best, owner[near], scores[near])
    false = np.sort(scores[~near])[::-1]
    allowed = int(max_false * count)
    limit = false[allowed] if len(false) > allowed else -np.inf
    top = np.full(count, -np.inf)
    np.maximum.at(top, owner, scores)
    return {"found": float((best[person] > limit).mean()),
            "top": float((best[person] >= top[person]).mean())}


def compare(net, made, device):
    return (rate(made, made["spots"][:, 2]), rate(made, judge(net, made, device)))


def show(name, simple, ours):
    print(f"{name:16} | brightest spot {simple['found']:4.0%} | checker {ours['found']:4.0%} | "
          f"best spot is the person {simple['top']:4.0%} -> {ours['top']:4.0%}", flush=True)


def main(arguments=None):
    parser = argparse.ArgumentParser(description="Train the small checker of bright spots")
    parser.add_argument("--spots", type=Path, default=Path("data/library/spots"))
    parser.add_argument("--leave-out", nargs="*", choices=FOLDS, default=[],
                        help="train without this set, then test on it")
    parser.add_argument("--out", type=Path, help="train on every set and save here")
    parser.add_argument("--test", nargs="*", default=[],
                        help="with --out: score these, such as diver_sonar:val")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--no-strength", action="store_true", help="hide how bright the spot is")
    args = parser.parse_args(arguments)
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    every = [name for fold in FOLDS.values() for name in fold
             if (args.spots / f"{name}_train.npz").exists()]
    for fold in args.leave_out:
        used = [load(name, "train", args.spots) for name in every if name not in FOLDS[fold]]
        net = fit(join(used), device, args.seed, args.steps, not args.no_strength)
        tests = [(name, load(name, "train", args.spots)) for name in FOLDS[fold] if name in every]
        if fold == "uatd" and (args.spots / "uatd_val.npz").exists():
            tests.append(("uatd val", load("uatd", "val", args.spots)))
        for name, made in tests:
            show(name, *compare(net, made, device))
    if args.out:
        net = fit(join([load(name, "train", args.spots) for name in every]), device, args.seed,
                  args.steps, not args.no_strength)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        save(args.out, {"net": net.state_dict(), "sets": every, "seed": args.seed,
                        "steps": args.steps, "use_strength": not args.no_strength})
        print(f"saved {args.out}")
        for name in args.test:
            made = load(*name.split(":"), args.spots)
            show(name, *compare(net, made, device))


if __name__ == "__main__":
    main()
