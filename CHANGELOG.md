# Changelog

## How versions work
A version is three numbers, such as `0.2.1`:

| Number | Goes up when | Example |
|---|---|---|
| First | A whole stage is finished | `1.0.0` camera-only version done, `2.0.0` more sensors |
| Middle | Something new works, or a score or file format changes | `0.2.0` |
| Last | A bug is fixed and nothing else changes | `0.2.1` |

The code reads its version from `src/hydrosearch/__init__.py`. `CITATION.cff` and `README.md`
repeat it, and a test checks that they agree.

**To release:** tests and lint pass → move "Unreleased" notes under the new version → change the
number → merge → push a tag. The steps are in `CONTRIBUTING.md`.

**To work:** `main` always passes its tests. Make each plan step on its own branch, for example
`git switch -c tune-reads-index`, and merge it after review.

## Unreleased

## 0.2.0, 2027-01-02
A trained camera model with a final test score, the driver's screen in a browser, and our own sonar
network. The sonar network isn't ready to use.

- The README has charts, limitations and the steps to reproduce the scores
- `CITATION.cff`, `CONTRIBUTING.md` and `SECURITY.md`
- Pushing a version tag runs the tests, builds the package and publishes a GitHub release
- The built package now includes the two lists of pictures that training skips
- `lab/sonar_net/spots.py` and `checker.py` cut out bright spots and judge them. Not scored yet
- `vision/follow.py` and `lab/sonar_net/follow_score.py` follow a moving person. Not scored yet
- `lab/charts.py` draws the score charts in `docs/images/charts`. Needs the `charts` extra
- `vision/movement.py` finds what moved for a sonar that stands still. `sonar_net/lake.py --movement`
- Sonar training adds cluttered backgrounds, saves every epoch and pauses when the computer is hot
- `lab/sonar_net/network.py` has three EchoRay parts, switched on with `train.py --parts`
- The library has `tank_divers` and `swimmers`, from the marked sonar videos
- `data/mark.py` marks the diver in sonar pictures by hand, with a click
- `lab/sonar_net/train.py --more` also trains on the victims, umdd and basin_oculus sets
- `data/more_sonar.py` and `data/library.py --more` add the gathered sets to the library, and mark the
  diver in umdd and basin_oculus
- `vision/fans.py` reads the fan pictures of four more sonars, through `vision/reader.py`
- `data/gather.py` downloads open sonar pictures from other places and keeps only the sonar files
- `lab/sonar_net/lake.py` tries our sonar network on lake day 1, by the same rules as the YOLO test
- `lab/sonar_net/train.py` trains our sonar network, resumes, and stops before memory runs out
- `lab/sonar_net/losses.py`: focal loss for the heatmap and CIoU for the boxes
- `lab/sonar_net/network.py`: our own sonar network, 1.5 million weights, with a heatmap and boxes
- `lab/sonar_net/targets.py` turns boxes and points into the heatmaps the sonar network learns from
- `lab/sonar_net/pictures.py` loads sonar pictures, all ten kinds of object, and the sonar settings
- `lab/sonar_net/changes.py` fades objects and roughens the background in sonar training pictures
- `vision/reader.py` turns UATD and lake sonar pictures into one common form and moves their labels.
  It replaces the 0.05 m grid that was in `vision/sonar.py`
- The picture database keeps the sonar's frequency, beams, range in the lake, and groups of near-copies
- `lab/train.py --seed` repeats a run with other luck. The averaged model now covers about 1,000 steps
- `lab/sonar_net/score.py` scores sonar models at 1 false alarm per 100 empty pictures
- `lab/train.py --sonar` trains a sonar person finder. Camera training is back at 416 x 416 pixels
- `vision/sonar.py` prepares sonar pictures the same way for training and for use
- `lab/lake.py` tries the sonar model on another sonar in a German lake
- `lab/final.py` gives the final camera score on the test photos: AP50, people found, false alarms
- Training tries score thresholds down to 0.002. `--resume` works again: it couldn't read `last.pt`
- `tune` reads the true boxes from `index.jsonl`, so it works on our prepared photos
- `tune` tries every score threshold and compares raw, cleaned and combined views at the same
  false-alarm limit, 0.1 per photo by default. `runs/tune.csv` has a new `min_score` column
- The view is now only "usable" or "poor". Every status without a person says "people may be missed".
  This changes the `status` text in the log
- `watch` also saves the raw camera video, as `runs/<name>_raw00.avi` and so on
- The browser page lists sightings, one per 10 seconds without a box, not "possible people"
- The code is under the Apache 2.0 licence
- GitHub runs the tests and lint on every push to `main`. The README has an example picture
- `data/library.py`: one database of every camera and sonar picture, with fair splits
- `docs/architecture.md`: a draft of the AI design for the final robot
- `data/land.py`: prepares everyday COCO photos. Training mixes them in and reports a dry-land score
- `lab/train.py`: trains YOLOX-Nano on our photos. Needs `uv sync --extra dev --extra train`
- `lab/not_empty.txt`: 179 training photos wrongly labelled "nobody", which training skips
- `live/browser.py`: the driver's screen as a web page, for a camera, a phone or a recorded video
- `lab/pack.py` and `share/`: one ZIP with a guide and start buttons, for people who don't program
- `watch` handles at most 10 camera frames a second, always the newest, and shrinks wide pictures
- The HOG detector is gone. It crashed with OpenCV 5. `--model` now defaults to YOLOX-Nano
- `merge` keeps two overlapping people as two. Each raw box pairs with one cleaned box at most

## 0.1.0, 2026-12-29
First version. Runs on photos and video with an untrained detector.

- Data download and preparation, from agradut-vision
- Colour cleaning, water simulator, trust score, raw + cleaned detection, video view and log
- Known gaps: `tune` can't read our prepared photos, `merge` can drop one of two overlapping people,
  and the trust score isn't reliable. See `docs/plan.md`
