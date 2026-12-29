# HydroSearch

Finds people in underwater video and tells the driver how far to trust the view. It is the
person-finding software for Agradut, a small tethered underwater rescue robot.

> Research prototype. "NOTHING SEEN" never means "nobody is there".

    camera frame --+--> detector ------------------+--> merge --> driver view + log
                   +--> Cleaner --> detector ------+
                   +--> trust score ---------------+

## Set up

    uv venv && uv pip install -e ".[dev]"
    .venv/bin/pytest

`data` is a link to `../agradut-vision/data`, so 11 GB isn't stored twice. On another computer,
delete the link and run `python -m hydrosearch.fetch` then `python -m hydrosearch.prepare`.
**While the link exists, `prepare` replaces the photos used by both repos.**

## Run

    .venv/bin/python -m hydrosearch.clean photo.jpg
    .venv/bin/python -m hydrosearch.simulate dry_land_photo.jpg --depth 5 --distance 2 --murk 0.3
    .venv/bin/python -m hydrosearch.watch dive.mp4 --model data/models/yolox_nano.onnx
    .venv/bin/python -m hydrosearch.watch 0 --show --model data/models/yolox_nano.onnx

`tune` can't read our prepared photos yet. That is step 1 in [docs/plan.md](docs/plan.md).

## Files

| File | What it does |
|---|---|
| `fetch.py` | Downloads the open data and checks it |
| `prepare.py` | Makes the clean set, with a fair train, val and test split |
| `clean.py` | Fixes colour and contrast |
| `simulate.py` | Makes a dry-land photo look underwater |
| `quality.py` | Trust score. **Not reliable yet** |
| `detect.py` | Finds people in one photo |
| `pipeline.py` | Combines raw and cleaned detections |
| `watch.py` | Runs on video, shows the driver, writes a log |
| `tune.py` | Picks cleaning settings by people found |

## Documents

- [docs/context.md](docs/context.md): the whole project from zero. Read this first
- [docs/plan.md](docs/plan.md): what to build next
- [docs/maths.md](docs/maths.md): every formula and why it works
- [docs/decisions.md](docs/decisions.md): every choice and its reason
- [docs/results.md](docs/results.md): every score, including bad ones
- [docs/design/](docs/design): diagrams of the long-term system
