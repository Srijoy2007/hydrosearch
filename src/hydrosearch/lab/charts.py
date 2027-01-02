import argparse
import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")           #NOTE: no window
from matplotlib import pyplot as plt

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, SOFT, GRID = "#191919", "#666666", "#e4e4e4"
LIMIT = "at most 0.1 false alarms per picture"

#NOTE: from results.md
FINAL = {"Ready-made": [0.298, 0.540, 0.249], "Trained": [0.849, 0.679, 0.880]}
PLACES = {"Ready-made": [16.9, 8.7, 53.5], "Underwater photos": [84.8, 7.7, 1.6],
          "Underwater + everyday": [84.8, 23.5, 36.9]}
ALARMS = [0.02, 0.05, 0.1, 0.2]
TRADE = {"Ready-made": [7.6, 12.6, 16.9, 22.8], "Trained": [73.6, 79.3, 84.8, 87.5]}
SONARS = ["YOLOX\nseed 0", "YOLOX\nseed 1", "YOLOX\nseed 2",
          "sonar_net0", "sonar_net1", "sonar_net2", "sonar_net3"]
GAP = {"Same dataset (UATD val)": [93.7, 89.7, 96.0, 91.9, 86.6, 66.8, 65.5],
       "New place (German lake)": [0, 0, 0.08, 3.44, 25.06, 8.80, 20.20]}
MOVEMENT = {"Still picture": [25.06, 8.80, 20.20], "With movement": [47.69, 14.75, 27.83]}


def start(title, note, panels=1, wide=8):
    figure, axes = plt.subplots(1, panels, figsize=(wide, 4.5), sharey=True, squeeze=False)
    figure.suptitle(title, x=0.01, y=0.98, ha="left", fontsize=14, weight="bold", color=INK)
    figure.text(0.01, 0.89, note, ha="left", va="top", fontsize=9, color=SOFT)
    for axis in axes[0]:
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.spines["bottom"].set_color(GRID)
        axis.grid(axis="y", color=GRID, linewidth=0.8)
        axis.set_axisbelow(True)
        axis.tick_params(colors=SOFT, length=0)
    return figure, axes[0]


def finish(figure, path, bottom=0.0):
    figure.tight_layout(rect=(0, bottom, 1, 0.87))
    figure.savefig(path, dpi=160, facecolor="white")
    plt.close(figure)
    print(path)


def legend(figure, axis):
    figure.legend(*axis.get_legend_handles_labels(), loc="lower center", ncols=3,
                  frameon=False, fontsize=9, labelcolor=INK)


def bars(path, title, note, names, series, colours, unit="%", wide=8):
    figure, (axis,) = start(title, note, wide=wide)
    width = 0.8 / len(series)
    for i, (label, values) in enumerate(series.items()):
        places = np.arange(len(names)) + (i - (len(series) - 1) / 2) * width
        drawn = axis.bar(places, values, width * 0.92, color=colours[i], label=label)
        texts = [f"{v:.1f}%" if unit == "%" else f"{v:.3f}" for v in values]
        axis.bar_label(drawn, texts, padding=2, fontsize=8, color=INK)
    axis.set_xticks(range(len(names)), names, color=INK)
    axis.set_ylim(0, 100 if unit == "%" else 1)
    axis.set_ylabel("People found (%)" if unit == "%" else unit, color=SOFT)
    legend(figure, axis)
    finish(figure, path, 0.07)


def trade(path):
    figure, (axis,) = start("The trained camera model finds more at every false-alarm level",
                            "Validation photos: 1,143 photos, 1,782 people. Raw view.")
    for (label, values), colour in zip(TRADE.items(), (BLUE, AQUA)):
        axis.plot(ALARMS, values, "o-", color=colour, linewidth=2, markersize=7, label=label)
        for x, y in zip(ALARMS, values):
            axis.annotate(f"{y}%", (x, y), (0, 8), textcoords="offset points", ha="center",
                          fontsize=8, color=INK)
    axis.set_xticks(ALARMS)
    axis.set_ylim(0, 100)
    axis.set_xlabel("Most false alarms allowed per photo", color=SOFT)
    axis.set_ylabel("People found (%)", color=SOFT)
    legend(figure, axis)
    finish(figure, path, 0.07)


def column(run, name):
    with open(run / "log.csv") as file:
        rows = list(csv.DictReader(file))
    return [int(r["epoch"]) for r in rows], [100 * float(r[name]) for r in rows]


def curves(path, title, note, panels, wide):
    figure, axes = start(title, note, len(panels), wide)
    for axis, (name, run, key) in zip(axes, panels):
        epochs, found = column(run, key)
        best = int(np.argmax(found))
        axis.plot(epochs, found, color=BLUE, linewidth=2)
        axis.plot(epochs[best], found[best], "o", color=BLUE, markersize=8)
        axis.annotate(f"highest {found[best]:.1f}%, epoch {epochs[best]}", (epochs[best], found[best]),
                      (0, 9), textcoords="offset points", fontsize=8, color=INK,
                      ha="right" if best > len(epochs) / 2 - 1 else "left")
        axis.set_title(name, fontsize=10, color=INK)
        axis.set_xlabel("Epoch", color=SOFT)
        axis.set_ylim(0, 105)
        axis.xaxis.get_major_locator().set_params(integer=True)
    axes[0].set_ylabel("People found (%)", color=SOFT)
    finish(figure, path)


def main(arguments=None):
    parser = argparse.ArgumentParser(description="Draw the score charts for the README")
    parser.add_argument("--out", type=Path, default=Path("docs/images/charts"))
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    options = parser.parse_args(arguments)
    out, runs = options.out, options.runs
    out.mkdir(parents=True, exist_ok=True)

    bars(out / "camera_final.png", "Final camera test: training raised the score on both datasets",
         "AP50 on 2,714 test photos, used once. Same datasets as training, other scenes.",
         ["All photos\n(3,671 people)", "Drowning set\n(577 people)", "VDD-C divers\n(3,094 people)"],
         FINAL, (BLUE, AQUA), "AP50")
    bars(out / "camera_places.png", "The camera model is much weaker in water it has never seen",
         f"People found, {LIMIT}. Box overlap 0.5. Validation scores.",
         ["Familiar water", "A new lake", "Dry land"], PLACES, (BLUE, ORANGE, AQUA))
    trade(out / "camera_false_alarms.png")
    bars(out / "sonar_gap.png", "A high sonar score on one dataset does not carry over to a new place",
         "UATD val: 223 people, 1 false alarm per 100 empty pictures. Lake: 1,193 pictures, "
         f"{LIMIT}.\nLake score limits were chosen on the lake itself, so they are optimistic. "
         "Nets 1 to 3 also learned from wrong basin_oculus marks.",
         SONARS, GAP, (BLUE, ORANGE), wide=10)
    bars(out / "sonar_movement.png", "Movement helps, but only for a still sonar and a moving person",
         f"Lake divers found, box contains the diver, {LIMIT}. 1,193 pictures.\n"
         "Optimistic: the score limit was chosen on these same pictures.",
         SONARS[4:], MOVEMENT, (BLUE, AQUA))

    land = runs / "train_land"
    nets = [runs / f"sonar_net{i}" for i in range(4)]
    if not all((run / "log.csv").exists() for run in [land, *nets]):
        print("No training logs here, so the two training charts are left as they were")
        return
    curves(out / "camera_training.png", "Camera training, epoch by epoch",
           f"Validation, {LIMIT}. Epoch 0 is the ready-made model. Epoch 29 was kept.",
           [("Underwater", land, "water_found"), ("Dry land", land, "land_found")], 9)
    curves(out / "sonar_training.png", "Sonar training: longer is not better",
           "UATD val, 1 false alarm per 100 empty pictures. These scores do not predict the lake.",
           [(run.name, run, "found") for run in nets], 12)


if __name__ == "__main__":
    main()
