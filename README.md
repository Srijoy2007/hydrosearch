# HydroSearch

**Finds people in underwater video, and is honest about what it can't see.**

HydroSearch is the person-finding software for Agradut, a small tethered robot that searches flood
water too dangerous for divers. It boxes possible people, shows the driver a cleaned-up picture, and
records everything.

> **Research prototype, not a safety device.** It misses people. "NOTHING SEEN" never means "nobody
> is there".

## Results so far

People found in 1,143 validation photos (1,782 people), at no more than 0.1 false alarms per photo:

| Model | People found |
|---|---|
| YOLOX-Nano, ready-made | 16.9% |
| **YOLOX-Nano, trained on our underwater photos** | **84.8%** |

These are validation scores, used to choose settings. The final test hasn't been run. Every score,
including the bad ones, is in [docs/results.md](docs/results.md).

## How it works

```mermaid
flowchart LR
    camera[Camera or video] --> raw[Find people]
    camera --> clean[Clean the colours] --> again[Find people]
    camera --> view[Is the view poor?]
    raw --> merge[Merge the boxes]
    again --> merge
    merge --> screen[Driver's screen]
    view --> screen
    merge --> log[Video and log]
```

Cleaning can add a person but never remove one found in the raw picture.

## Quick start

You need [uv](https://docs.astral.sh/uv/) and the model file (see [Data](#data)).

```sh
uv sync --extra dev                                # set up
.venv/bin/pytest                                   # check that it works
.venv/bin/python -m hydrosearch.live.browser       # open the driver's screen
```

The page works with a webcam, a phone or a recorded video. Only your own computer can open it.

**For someone who doesn't program:** `python -m hydrosearch.lab.pack` makes `runs/HydroSearch.zip`,
with a plain guide and start buttons for Windows, Mac and Linux.

## Commands

Run each with `.venv/bin/python -m`, and add `--help` to see its options.

| Command | What it does |
|---|---|
| `hydrosearch.live.browser` | The driver's screen, as a web page |
| `hydrosearch.live.watch dive.mp4` | The same, in a plain window or without one |
| `hydrosearch.vision.clean photo.jpg` | Clean one photo |
| `hydrosearch.vision.simulate photo.jpg` | Make a dry-land photo look underwater |
| `hydrosearch.lab.tune data/ready/val` | Compare raw, cleaned and combined views fairly |
| `hydrosearch.lab.train` | Train the model. First run `uv sync --extra dev --extra train` (about 6 GB) |
| `hydrosearch.lab.pack` | Make the ZIP to share |

To use a model you trained, add `--model runs/train/best.onnx --min-score 0.5`.

## Folders

```
hydrosearch/
├── src/hydrosearch/
│   ├── data/      get the photos ready:   fetch, prepare
│   ├── vision/    one picture at a time:  clean, simulate, quality, detect
│   ├── live/      a running dive:         pipeline, watch, browser
│   └── lab/       work done on land:      tune, train, pack
│       └── yolox/     the YOLOX network, copied from the official code
├── tests/         one test file per module
├── share/         the guide and start buttons that go in the ZIP
├── docs/          the plan, decisions, results and maths
├── data/          photos and models   (not in git)
└── runs/          recordings and trained models   (not in git)
```

`lab` may use `live`, and `live` may use `vision`, never the other way round. So the robot can run
without the lab code. `tests/test_structure.py` checks this.

## Data

| Data | Used for | Licence |
|---|---|---|
| [VDD-C](https://doi.org/10.13020/6qrp-wy09), de Langis, Fulton and Sattar | Divers and swimmers | CC BY-SA 3.0 US |
| [Underwater Drowning Detection](https://doi.org/10.6084/m9.figshare.29497235.v2) | Swimmers acting | **None stated: private use only** |
| [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX), Megvii | Starting model and network code | Apache 2.0 |

```sh
.venv/bin/python -m hydrosearch.data.fetch yolox_nano    # only the model, 4 MB
.venv/bin/python -m hydrosearch.data.fetch               # everything, about 10 GB
.venv/bin/python -m hydrosearch.data.prepare             # build the training set
```

On the main computer, `data` is a link to `../agradut-vision/data`, and **`prepare` replaces the
photos for both repos**. Never commit the photos, or publish a model trained on the drowning set.

## Documents

| Read | For |
|---|---|
| [docs/context.md](docs/context.md) | The whole project from zero. Start here |
| [docs/plan.md](docs/plan.md) | What is done and what comes next |
| [docs/decisions.md](docs/decisions.md) | Every choice and its reason |
| [docs/results.md](docs/results.md) | Every score |
| [docs/maths.md](docs/maths.md) | Every formula and why it works |
| [docs/design/](docs/design) | Diagrams of the long-term system |
| [CHANGELOG.md](CHANGELOG.md) | What changed in each version |
