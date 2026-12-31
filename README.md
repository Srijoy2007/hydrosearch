# HydroSearch

[![tests](https://github.com/Srijoy2007/hydrosearch/actions/workflows/tests.yml/badge.svg)](https://github.com/Srijoy2007/hydrosearch/actions/workflows/tests.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
[![Licence: Apache 2.0](https://img.shields.io/badge/licence-Apache%202.0-green)](LICENSE)
![Status: research prototype](https://img.shields.io/badge/status-research%20prototype-orange)

**Finds people in underwater video, and is honest about what it can't see.**

HydroSearch is the person-finding software for Agradut, a small tethered robot meant to search flood
water that is too dangerous for divers. It boxes possible people, shows the driver a cleaned-up
picture, and records everything.

![A diver boxed in a camera picture, beside the sonar picture from the same moment](docs/images/camera-and-sonar.jpg)

*Left: our camera model finds a diver in a lake it never trained on. Right: sonar, same moment.
The green circle is the dataset's own label. Our sonar model can't find this diver yet.
Pictures: Köken and Wehbe, DFKI, [CC BY 4.0](https://zenodo.org/records/10220989), with our markings added.*

> **Research prototype, not a safety device.** It misses people. "NOTHING SEEN" never means "nobody
> is there".

## Why it's different

Most detectors only say "person found". Rescuers also need to know **which places can safely be
crossed off**. A robot that reports "all clear" when it was really blind could cost a life. So we
are working on when "nothing seen" can be trusted, and when it can't.

## Results so far

People found, at no more than 0.1 false alarms per photo:

| Model | Familiar water | A new lake | Dry land |
|---|---|---|---|
| YOLOX-Nano, ready-made | 16.9% | 8.7% | **53.5%** |
| Trained on underwater photos | **84.8%** | 7.7% | 1.6% |
| **Trained on underwater and everyday photos** | **84.8%** | **23.5%** | 36.9% |

- **New water is still hard.** It often finds the diver in the new lake, but draws the box too big.
  With a looser rule for the box it finds 67.2%, against 18.7% for the ready-made model.
- These are validation scores, used to choose settings. In the **final test**, on 2,714 photos kept
  apart, the last model scored 0.849 AP50. The ready-made one scored 0.298.
- Every score, including the bad ones, is in [docs/results.md](docs/results.md).

## Status

| Part | State |
|---|---|
| Camera person finder | Works, needs more kinds of water |
| Driver's screen, recording and log | Works |
| Picture database with fair splits | Works |
| Sonar person finder | First model fails with another sonar in a new lake. [A new one](#the-new-sonar-person-finder) is being built |
| Following people between frames | Planned |
| Search map from camera, sonar and position | Designed, see [docs/architecture.md](docs/architecture.md) |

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

## The new sonar person finder

Muddy water blinds a camera, but not a sonar. Our first sonar model finds 88.8% of people in another
session of the dataset it learned from, but **at most 0.2% of divers in a lake seen by another
sonar**. It learned how one sonar's pictures look, not what a person looks like. So we are building
a new one.

![From raw echo to a probability on the map](docs/sonar_person_finder.png)

1. **Make every sonar look the same.** Compare each echo with the others at the same distance, then
   redraw the picture as a map with 0.05 m per pixel. A person is then the same size at 5 m and 25 m.
2. **Find objects with a small network.** About 1.3 million weights, so it has less room to memorise
   the few bodies we have. It marks the centre of each object on a heatmap.
3. **Turn a score into a probability.** Check the size and shadow, correct the score, and add up
   several looks on the map. Looks from the same side count for less.

| Idea | Why | State |
|---|---|---|
| Brightness compared at the same distance | Sonars and their settings differ | Built |
| Same metres per pixel everywhere | A person no longer changes size | Built |
| Score at 1 false alarm per 100 empty pictures | A driver can't check constant alarms | Built |
| Group pictures by real recording | Near-copies make a score look better than it is | Next |
| Small network with a heatmap | It can learn from boxes and from points | Designed |
| Learn all ten object types | Tyres and buckets teach it "not a person" | Designed |
| Tell the network the sonar's settings (FiLM) | It can allow for range and frequency | Designed |
| Paste an echo with its shadow, sideways only | New backgrounds, with the shadow still right | Designed |
| Size and shadow checker | Fewer false alarms | Designed |
| Add up looks on the map | One clear look counts, and a new side counts more | Designed |

**The new network isn't trained yet, so it has no score.** It needs an imaging sonar. The first robot
has a single-beam sonar, which can't make these pictures. More bodies, sonars and places would help
most. The full design and its formulas are in
[the sonar plan (PDF)](docs/Sonar%20person%20finder%20architecture%20and%20mathematics.pdf).

## Quick start

You need [uv](https://docs.astral.sh/uv/). These commands are for Linux and Mac.

```sh
git clone https://github.com/Srijoy2007/hydrosearch.git
cd hydrosearch
uv sync --extra dev                                # set up
.venv/bin/python -m hydrosearch.data.fetch yolox_nano    # the ready-made model, 4 MB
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
| `hydrosearch.lab.lake MODEL` | Try a sonar model in a new place |
| `hydrosearch.lab.final MODEL --min-score 0.47` | Final camera score. Never tune on it |
| `hydrosearch.lab.pack` | Make the ZIP to share |

Our trained models are not published, because some of their training photos have no licence. To use
one you trained yourself, add `--model runs/train/best.onnx --min-score 0.5`.

## Folders

```
hydrosearch/
├── src/hydrosearch/
│   ├── data/      get the photos ready:   fetch, prepare, land, library
│   ├── vision/    one picture at a time:  clean, simulate, quality, detect, sonar
│   ├── live/      a running dive:         pipeline, watch, browser
│   └── lab/       work done on land:      tune, train, lake, final, pack
│       ├── sonar_net/ the new sonar person finder, being built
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
| [COCO 2017](https://cocodataset.org) validation photos | Everyday people and rooms | Labels CC BY 4.0, photos vary |
| [UATD](https://doi.org/10.6084/m9.figshare.21331143), Xie, Yang and Qiu | Sonar pictures with body models | CC BY 4.0 on the paper, none stated on the data |
| [Diver detection](https://zenodo.org/records/10220989), Köken and Wehbe | Divers seen by camera and sonar | CC BY 4.0 |
| [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX), Megvii | Starting model and network code | Apache 2.0 |

```sh
.venv/bin/python -m hydrosearch.data.fetch yolox_nano    # only the model, 4 MB
.venv/bin/python -m hydrosearch.data.fetch               # everything, about 24 GB
.venv/bin/python -m hydrosearch.data.prepare             # build the underwater set
.venv/bin/python -m hydrosearch.data.land                # build the everyday set
.venv/bin/python -m hydrosearch.data.library             # list everything in one database
```

On the main computer, `data` is a link to `../agradut-vision/data`, and **`prepare` replaces the
photos for both repos**. Never commit the photos, or publish a model trained on the drowning set.

## Documents

| Read | For |
|---|---|
| [docs/context.md](docs/context.md) | The whole project from zero. Start here |
| [docs/architecture.md](docs/architecture.md) | The AI design for the final robot |
| [The sonar plan (PDF)](docs/Sonar%20person%20finder%20architecture%20and%20mathematics.pdf) | The new sonar person finder, with its formulas |
| [docs/plan.md](docs/plan.md) | What is done and what comes next |
| [docs/decisions.md](docs/decisions.md) | Every choice and its reason |
| [docs/results.md](docs/results.md) | Every score |
| [docs/maths.md](docs/maths.md) | Every formula and why it works |
| [docs/design/](docs/design) | Diagrams of the long-term system |
| [CHANGELOG.md](CHANGELOG.md) | What changed in each version |

## Licence

Our code is under the [Apache 2.0 licence](LICENSE). The YOLOX code in `src/hydrosearch/lab/yolox` is
by Megvii, also Apache 2.0, with its own licence file in that folder.

This doesn't cover the datasets, which keep the licences listed under [Data](#data), or the example
picture above, which is CC BY 4.0.
