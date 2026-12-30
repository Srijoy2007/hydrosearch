# Changelog

## How versions work
A version is three numbers, such as `0.2.1`:

| Number | Goes up when | Example |
|---|---|---|
| First | A whole stage is finished | `1.0.0` camera-only version done, `2.0.0` more sensors |
| Middle | Something new works, or a score or file format changes | `0.2.0` |
| Last | A bug is fixed and nothing else changes | `0.2.1` |

The version is written in `src/hydrosearch/__init__.py`. The app needs a copy in `app/package.json`,
and a test fails if they differ.

**To release:** tests and lint pass → move "Unreleased" notes under the new version → change the
number in both places (`npm version 0.2.0 --no-git-tag-version` inside `app`) → commit → `git tag -a v0.2.0 -m "what changed"`.

**To work:** `main` always passes its tests. Make each plan step on its own branch, for example
`git switch -c tune-reads-index`, and merge it after review.

## Unreleased

- `app/`: a desktop app for the driver, built with Electron and React. It starts Python by itself
- GitHub now checks every branch, the app, the lock file, and that a release tag matches the version
- The browser page has a new dark screen: a timeline with a mark for each sighting, any sighting
  opened large, a help panel and keys. Red now only ever means "possible person"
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
