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
delete the link and run `python -m hydrosearch.data.fetch` then `python -m hydrosearch.data.prepare`.
**While the link exists, `prepare` replaces the photos used by both repos.**

## Run

    .venv/bin/python -m hydrosearch.live.browser    # the driver's screen, in the web browser
    .venv/bin/python -m hydrosearch.lab.pack        # a ZIP for someone who doesn't program

The ZIP is `runs/HydroSearch.zip`. Its guide and start buttons come from `share/`.

    .venv/bin/python -m hydrosearch.vision.clean photo.jpg
    .venv/bin/python -m hydrosearch.vision.simulate dry_land_photo.jpg --depth 5 --distance 2 --murk 0.3
    .venv/bin/python -m hydrosearch.live.watch dive.mp4 --model data/models/yolox_nano.onnx
    .venv/bin/python -m hydrosearch.live.watch 0 --show --model data/models/yolox_nano.onnx
    .venv/bin/python -m hydrosearch.lab.tune data/ready/val --limit 20 --model data/models/yolox_nano.onnx

## Folders

    src/hydrosearch/
    ├── data/       get the photos ready
    │   ├── fetch.py      downloads the open data and checks it
    │   └── prepare.py    makes the clean set, with a fair train, val and test split
    ├── vision/     one picture at a time
    │   ├── clean.py      fixes colour and contrast
    │   ├── simulate.py   makes a dry-land photo look underwater
    │   ├── quality.py    warns when the view is poor. Cannot predict misses
    │   └── detect.py     finds people
    ├── live/       a running dive
    │   ├── pipeline.py   combines raw and cleaned detections
    │   ├── watch.py      runs on video, shows the driver, writes a log
    │   ├── browser.py    the same dive, shown as a web page
    │   └── page.html     that page
    └── lab/        experiments on land, never on the robot
        ├── tune.py       picks cleaning settings by people found
        └── pack.py       makes the ZIP to share

    tests/          one test file per module, plus known_gaps
    docs/           context, plan, maths, decisions, results

**Who may import whom:** `lab` → `live` → `vision`. `data` stands alone. Never the other way round, so
the robot can run without the lab code. `tests/test_structure.py` checks this.

**Coming later:** training goes in `lab/`. Sonar, depth and position get a new `sensors/` folder in
version B. We make a folder when its first file exists, not before.

## Documents

- [docs/context.md](docs/context.md): the whole project from zero. Read this first
- [docs/plan.md](docs/plan.md): what to build next
- [docs/maths.md](docs/maths.md): every formula and why it works
- [docs/decisions.md](docs/decisions.md): every choice and its reason
- [docs/results.md](docs/results.md): every score, including bad ones
- [docs/design/](docs/design): diagrams of the long-term system
- [CHANGELOG.md](CHANGELOG.md): what changed in each version, and how versions work
