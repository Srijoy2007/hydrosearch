# HydroSearch

[![tests](https://github.com/Srijoy2007/hydrosearch/actions/workflows/tests.yml/badge.svg)](https://github.com/Srijoy2007/hydrosearch/actions/workflows/tests.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
[![Version](https://img.shields.io/badge/version-0.2.0-blue)](CHANGELOG.md)
[![Licence: Apache 2.0](https://img.shields.io/badge/licence-Apache%202.0-green)](LICENSE)
![Status: research prototype](https://img.shields.io/badge/status-research%20prototype-orange)

**Finds people in underwater video, and is honest about what it can't see.**

HydroSearch is the person-finding software for Agradut, a small tethered robot meant to search flood
water that is too dangerous for divers. It boxes possible people, shows the driver a cleaned-up
picture, and records everything.

![A diver boxed in a camera picture, beside the sonar picture from the same moment](docs/images/camera-and-sonar.jpg)

*Left: our camera model finds a diver in a lake it never trained on. Right: sonar, same moment.
The green circle is the dataset's own label. Our first sonar model missed this diver.
Pictures: Köken and Wehbe, DFKI, [CC BY 4.0](https://zenodo.org/records/10220989), with our markings added.*

> **Research prototype, not a safety device.** It misses people. "NOTHING SEEN" never means "nobody
> is there".

## Why it's different

Most detectors only say "person found". Rescuers also need to know **which places can safely be
crossed off**. A robot that reports "all clear" when it was really blind could cost a life. So we
are working on when "nothing seen" can be trusted, and when it can't.

## Main findings

1. **Training helps a lot in familiar water.** The camera model went from 0.298 to **0.849** AP50 on
   2,714 test photos that were used only once.
2. **New water is still hard.** In a lake it never saw, the same model finds only **23.5%** of divers.
3. **A good sonar score can mean very little.** YOLOX found 90 to 96% of people in the sonar dataset it
   learned from, and almost none in a new lake.
4. **More varied sonar data helps most so far.** With it, our own network went from 3.4% to **25.1%** of
   lake divers. It is still not ready to use.

**Contents:** [Status](#status) · [Camera results](#camera-results) · [Sonar results](#sonar-results) ·
[How we measure](#how-we-measure) · [Limitations](#limitations) · [How it works](#how-it-works) ·
[Quick start](#quick-start) · [Reproduce the scores](#reproduce-the-scores) · [Data](#data) ·
[Versions](#versions) · [Cite](#cite)

## Status

| Part | State |
|---|---|
| Camera person finder | Works, needs more kinds of water |
| Driver's screen, recording and log | Works |
| Picture database with fair splits | Works |
| Sonar person finder | Trained, not ready. At best 25.1% of divers found in a new lake |
| Finding movement on sonar | Works only if the sonar stands still and the person moves |
| Checking bright spots, following a moving person | Written and tested as code, no recorded score yet |
| Search map from camera, sonar and position | Designed, see [docs/architecture.md](docs/architecture.md) |
| The robot | Not built yet. Nothing here has been tried on it, or in flood water |

## Camera results

![AP50 on the final camera test](docs/images/charts/camera_final.png)

| Final test photos | People | AP50, ready-made | AP50, trained | Found, ready-made | Found, trained |
|---|---|---|---|---|---|
| **All 2,714** | 3,671 | 0.298 | **0.849** | 18.2% | **81.4%** |
| Drowning set, 577 | 577 | 0.540 | **0.679** | 47.7% | **70.9%** |
| VDD-C divers, 2,137 | 3,094 | 0.249 | **0.880** | 12.7% | **83.4%** |

"Ready-made" is YOLOX-Nano as its authors released it. "Found" is at 0.102 false alarms per photo for
the ready-made model and 0.119 for ours. The score limits were chosen before the test.

![People found in familiar water, a new lake and on dry land](docs/images/charts/camera_places.png)

With a looser rule for the box (overlap 0.3), our model finds 67.2% in the new lake. So it often sees
the diver, but draws the box too big.

![People found at each false-alarm level](docs/images/charts/camera_false_alarms.png)

<details>
<summary>Training curve</summary>

![Camera training, epoch by epoch](docs/images/charts/camera_training.png)

</details>

## Sonar results

Muddy water blinds a camera, but not a sonar. Here the real test is a German lake, with another sonar
and no lake picture in training.

![Sonar scores on the same dataset and in a new place](docs/images/charts/sonar_gap.png)

| Network | Trained on | UATD val | New lake |
|---|---|---|---|
| YOLOX-Nano, 3 random starts | UATD | 89.7 to 96.0% | 0 to 0.08% |
| `sonar_net0` | UATD | 91.9% | 3.4% |
| `sonar_net1` | UATD and three more sets | 86.6% | **25.1%** |
| `sonar_net2` | The same, swimmer videos and added backgrounds, 14 epochs | 66.8% | 8.8% |
| `sonar_net3` | The same as `sonar_net2`, three extra network parts, 4 epochs | 65.5% | 20.2% |

- **These lake scores are optimistic.** The score limit was chosen on the same lake pictures. With the
  limit chosen on UATD instead, `sonar_net1` finds 11.2%.
- **Some labels were wrong.** Most marks in one set, `basin_oculus`, sit on a fixed object and not on
  the diver. `sonar_net1`, `2` and `3` all learned from them.
- **The runs differ in more than one way**, so we can't say what each single change did.

![Sonar with and without movement](docs/images/charts/sonar_movement.png)

Adding what moved raises `sonar_net1` to 47.7%. **It can't help with someone who lies still**, and they
are who we search for. So movement may only add a detection, never remove one.

<details>
<summary>Training curves</summary>

![Sonar training, epoch by epoch](docs/images/charts/sonar_training.png)

</details>

Every score, including the bad ones, is in [docs/results.md](docs/results.md).

## How we measure

| Rule | Why |
|---|---|
| Split by whole scene, not by photo | Video frames look alike, so a random split would test on near-copies |
| Compare at the same false-alarm rate | The same score limit means different things for different models |
| Use the camera test photos once, after every choice | A test that helps to choose is no longer a test |
| Leave out 98 sonar near-copies that cross splits | They make a score look better than it is |
| Never train on the lake | It shows what happens in a new place |
| Write down bad results too | They say what not to try again |

| Score | Counts as found | False alarms allowed |
|---|---|---|
| Camera, "found" | Box overlaps the person by 0.5 or more (IoU) | 0.1 per photo |
| Camera, AP50 | The same | All levels, summed up in one number |
| Sonar, UATD val | A box matches the person | 1 per 100 pictures without a person |
| Sonar, lake | Box contains the diver's point | 0.1 per picture |

The formulas are in [docs/maths.md](docs/maths.md).

## Limitations

- **It misses people.** In the drowning photos, about 3 in 10.
- **The data is narrow.** Mostly divers and swimmers. No real victims, and hardly any still, clothed
  people or muddy water.
- **The camera needs light and clear water.** Our working estimate is about 2 m of visibility or more.
  It hasn't been tested in water yet.
- **Most pictures are video frames.** There are far fewer scenes than pictures, so small differences
  in score mean little. For this reason we give no confidence intervals.
- **Most networks were trained once.** Three random starts of one sonar model gave 89.7 to 96.0%, so
  luck matters.
- **We have studied the lake too closely** for it to be a fair final sonar test. We need a new place.
- **The sonar finder needs an imaging sonar.** The first robot has a single-beam one, which can't make
  these pictures.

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

### The sonar network

![From raw echo to a probability on the map](docs/sonar_person_finder.png)

1. **Make every sonar look the same.** Compare each echo with the others at the same distance, then
   redraw the picture as a map with 0.05 m per pixel. A person is then the same size at 5 m and 25 m.
2. **Find objects with a small network.** About 1.5 million weights, so it has less room to memorise
   the few bodies we have. It marks the centre of each object on a heatmap.
3. **Turn a score into a probability.** Check the size and shadow, and add up several looks on the map.
   This part isn't finished.

The full design is in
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

## Reproduce the scores

You need the data (about 24 GB, more for the extra sonar sets) and an NVIDIA graphics card. We used an
RTX 4050 with 6 GB. Random starts and hardware change the scores a little.

```sh
uv sync --extra dev --extra train --extra charts         # about 6 GB

# Get the data ready
.venv/bin/python -m hydrosearch.data.fetch
.venv/bin/python -m hydrosearch.data.prepare             # underwater photos
.venv/bin/python -m hydrosearch.data.land                # everyday photos
.venv/bin/python -m hydrosearch.data.library             # one database of everything

# Camera: about 65 minutes, then the final score
.venv/bin/python -m hydrosearch.lab.train --out runs/train_land
.venv/bin/python -m hydrosearch.lab.final runs/train_land/best.onnx --min-score 0.47

# Sonar: a short run on UATD, then the lake
.venv/bin/python -m hydrosearch.lab.sonar_net.train --epochs 4 --out runs/my_sonar
.venv/bin/python -m hydrosearch.lab.sonar_net.lake runs/my_sonar/epoch04.pt

# Draw the charts on this page
.venv/bin/python -m hydrosearch.lab.charts
```

The chart numbers are typed in from `docs/results.md`, and a test checks that they are in that file.
The training curves come from the logs in `runs/`. The sonar scores above
can't be repeated exactly from this version, because the training code and data changed between runs.
Our hand-made marks for the swimmer videos are not in the repo either.

## Commands

Run each with `.venv/bin/python -m`, and add `--help` to see its options.

| Command | What it does |
|---|---|
| `hydrosearch.live.browser` | The driver's screen, as a web page |
| `hydrosearch.live.watch dive.mp4` | The same, in a plain window or without one |
| `hydrosearch.vision.clean photo.jpg` | Clean one photo |
| `hydrosearch.vision.simulate photo.jpg` | Make a dry-land photo look underwater |
| `hydrosearch.data.gather --list` | Show the extra sonar sets. Name one to download it |
| `hydrosearch.lab.tune data/ready/val` | Compare raw, cleaned and combined views fairly |
| `hydrosearch.lab.train --out FOLDER` | Train the camera model |
| `hydrosearch.lab.final MODEL --min-score 0.47` | Final camera score. Never tune on it |
| `hydrosearch.lab.sonar_net.train --out FOLDER` | Train the sonar network |
| `hydrosearch.lab.sonar_net.lake MODEL` | Try a sonar network in the lake. Add `--movement` for a still sonar |
| `hydrosearch.lab.charts` | Draw the charts |
| `hydrosearch.lab.pack` | Make the ZIP to share |

**Our trained models are not published**, because some of their training pictures have no licence. To
use one you trained yourself, add `--model runs/train_land/best.onnx --min-score 0.5`.

## Folders

```
hydrosearch/
├── src/hydrosearch/
│   ├── data/      get pictures ready:     fetch, prepare, land, library, gather, mark
│   ├── vision/    one source at a time:   clean, quality, detect, reader, fans, movement, follow
│   ├── live/      a running dive:         pipeline, watch, browser
│   └── lab/       work done on land:      tune, train, final, charts, pack
│       ├── sonar_net/ the sonar person finder
│       └── yolox/     the YOLOX network, copied from the official code
├── tests/         the tests
├── share/         the guide and start buttons that go in the ZIP
├── docs/          the plan, decisions, results, maths and charts
├── data/          photos and models   (not in git)
└── runs/          recordings and trained models   (not in git)
```

`lab` may use `live`, and `live` may use `vision`, never the other way round. So the robot can run
without the lab code. `tests/test_structure.py` checks this.

## Data

We don't share any dataset. The commands download each one from its authors.

| Data | Used for | Licence |
|---|---|---|
| [VDD-C](https://doi.org/10.13020/6qrp-wy09), de Langis, Fulton and Sattar | Divers and swimmers | CC BY-SA 3.0 US |
| [Underwater Drowning Detection](https://doi.org/10.6084/m9.figshare.29497235.v2) | Swimmers acting | **None stated: private use only** |
| [COCO 2017](https://cocodataset.org) validation photos | Everyday people and rooms | Labels CC BY 4.0, photos vary |
| [UATD](https://doi.org/10.6084/m9.figshare.21331143), Xie, Yang and Qiu | Sonar pictures with body models | CC BY 4.0 on the paper, none stated on the data |
| [Diver detection](https://zenodo.org/records/10220989), Köken and Wehbe | The lake and `basin`: divers on camera and sonar | CC BY 4.0 |
| [Forward-looking sonar detection](https://github.com/XingYZhu/Forward-looking-Sonar-Detection-Dataset) (`victims`) | Sonar pictures with victims, boats and planes | **None stated: private use only** |
| [`umdd`](https://zenodo.org/records/23877440), Oh, Sung, Park, Cho, Jin, Kang and Hur | A diver in a tank, on sonar | CC BY-NC 4.0 |
| Swimmer and diver videos ([lake](https://huggingface.co/datasets/syllogismrxs/Lake-Swimmer-2D-Imaging-Sonar-Dataset), [tank](https://huggingface.co/datasets/syllogismrxs/2014-01-24-ME-sonar-only-diver)), DeMarco, West and Howard | Moving people, on sonar | CC BY-NC 4.0 |
| [`litter`](https://zenodo.org/records/23601024), INESC TEC | Downloaded, not used for training yet | CC BY 4.0 |
| [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX), Megvii | Starting model and network code | Apache 2.0 |

Never commit the photos, or publish a model trained on the sets marked "private use only". On the main
computer, `data` is a link to `../agradut-vision/data`, and **`prepare` replaces the photos for both
repos**.

## Documents

| Read | For |
|---|---|
| [docs/context.md](docs/context.md) | The whole project from zero. Start here |
| [docs/architecture.md](docs/architecture.md) | The AI design for the final robot |
| [docs/plan.md](docs/plan.md) | What is done and what comes next |
| [docs/decisions.md](docs/decisions.md) | Every choice and its reason |
| [docs/results.md](docs/results.md) | Every score |
| [docs/maths.md](docs/maths.md) | Every formula and why it works |
| [docs/design/](docs/design) | Diagrams of the long-term system |
| [CONTRIBUTING.md](CONTRIBUTING.md) | How to help |
| [SECURITY.md](SECURITY.md) | How to report a security problem |

## Versions

This is version 0.2.0. Versions have three numbers, explained in [CHANGELOG.md](CHANGELOG.md) with
everything that changed. Each release has a git tag, such as `v0.2.0`. Before `1.0.0`, commands and file
formats may still change.

## Cite

Use the "Cite this repository" button on GitHub, which reads [CITATION.cff](CITATION.cff). Please also
cite the datasets you use. This work has not been peer reviewed.

## Licence

Our code is under the [Apache 2.0 licence](LICENSE). The YOLOX code in `src/hydrosearch/lab/yolox` is
by Megvii, also Apache 2.0, with its own licence file in that folder.

This doesn't cover the datasets, which keep the licences listed under [Data](#data), or the example
picture above, which is CC BY 4.0.
