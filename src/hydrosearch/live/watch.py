"""Run the system on a video or camera, show the driver, and log every frame.

    python -m hydrosearch.live.watch dive.mp4
    python -m hydrosearch.live.watch 0 --show                 # camera number 0
    python -m hydrosearch.live.watch 0 --show --simulate      # webcam, made to look underwater

Saves runs/<name>_watch.mp4 (what the driver saw) and runs/<name>_log.csv.
A camera also gives runs/<name>_raw00.avi, _raw01.avi...: each frame before any cleaning.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np

from hydrosearch.live.pipeline import CANNOT_SEE, PERSON, Seeker
from hydrosearch.vision.clean import Cleaner
from hydrosearch.vision.detect import add_detector_options, make_detector
from hydrosearch.vision.simulate import degrade

RED, ORANGE, WHITE = (0, 0, 255), (0, 165, 255), (255, 255, 255)
RAW_FRAMES = 5000   # start a new raw file after this many. Very large .avi files can break
LOG_COLUMNS = ["frame", "seconds", "status", "people", "best_score", "sources",
               "quality", "reason", "scene_cut", "shift_blue", "shift_red",
               "gain_blue", "gain_green", "gain_red", "process_ms"]


def draw(result):
    """What the driver sees: cleaned photo, boxes and a status bar."""
    view = result.cleaned.copy()
    for d in result.detections:
        x, y, w, h = (round(v) for v in d.box)
        cv2.rectangle(view, (x, y), (x + w, y + h), RED, 2)
        cv2.putText(view, f"person {d.score:.2f} ({d.source})", (x, max(15, y - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, RED, 1, cv2.LINE_AA)

    q = result.quality
    text = f"{result.status} | view: {q.level}"
    if q.level == "poor":
        text += f" ({q.reason})"   # a reason only makes sense when something is wrong
    colour = {PERSON: RED, CANNOT_SEE: ORANGE}.get(result.status, WHITE)
    bar = np.zeros((30, view.shape[1], 3), np.uint8)
    # Shrink the text on narrow video rather than cutting off the reason.
    width = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)[0][0]
    size = 0.55 * min(1.0, (view.shape[1] - 16) / width)
    cv2.putText(bar, text, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, size, colour, 1, cv2.LINE_AA)
    return np.vstack([bar, view])


def log_row(number, seconds, result, cleaner, ms):
    numbers = cleaner.correction if cleaner.correction is not None else [np.nan] * 5
    return [number, f"{seconds:.3f}", result.status, len(result.detections),
            f"{max((d.score for d in result.detections), default=0):.3f}",
            "+".join(d.source for d in result.detections),
            f"{result.quality.score:.3f}", result.quality.reason, int(cleaner.was_cut),
            *(f"{n:.4f}" for n in numbers), f"{ms:.1f}"]


def open_writer(path, kind, fps, frame, backend=cv2.CAP_ANY):
    """Start a video file the same size as this frame. A failure must not stop the dive."""
    size = (frame.shape[1], frame.shape[0])
    writer = cv2.VideoWriter(str(path), backend, cv2.VideoWriter_fourcc(*kind), fps, size)
    if not writer.isOpened():
        print(f"WARNING: cannot save {path}; still running")
    return writer


def open_raw(path, fps, frame):
    """Nearly full quality, and still readable if the power is lost. An .mp4 is not."""
    writer = open_writer(path, "MJPG", fps, frame, cv2.CAP_OPENCV_MJPEG)
    writer.set(cv2.VIDEOWRITER_PROP_QUALITY, 95)
    return writer


def main():
    parser = argparse.ArgumentParser(description="Look for people in underwater video")
    parser.add_argument("source", help="video file, or a camera number such as 0")
    parser.add_argument("--settings", help="best.json made by hydrosearch.lab.tune")
    parser.add_argument("--reset-on-cut", action="store_true")
    parser.add_argument("--show", action="store_true", help="open a window; q quits")
    parser.add_argument("--simulate", action="store_true", help="pretend it is underwater")
    parser.add_argument("--depth", type=float, default=5.0)
    parser.add_argument("--distance", type=float, default=2.0)
    parser.add_argument("--murk", type=float, default=0.3)
    add_detector_options(parser)
    args = parser.parse_args()

    live = args.source.isdigit()
    if not live and not Path(args.source).is_file():
        parser.error(f"video not found: {args.source}")
    try:
        settings = json.loads(Path(args.settings).read_text())["settings"] if args.settings else {}
        cleaner = Cleaner(**settings, reset_on_cut=args.reset_on_cut)
        seeker = Seeker(make_detector(args), cleaner)
    except (OSError, ValueError, KeyError, TypeError, cv2.error) as error:
        parser.error(str(error))

    video = cv2.VideoCapture(int(args.source) if live else args.source)
    if not video.isOpened():
        parser.error(f"cannot open: {args.source}")
    if live:
        video.set(cv2.CAP_PROP_BUFFERSIZE, 1)   # prefer new frames over old ones
    fps = video.get(cv2.CAP_PROP_FPS)
    fps = fps if 1 <= fps <= 240 else 25.0

    name = f"camera{args.source}" if live else Path(args.source).stem
    if live:
        name += time.strftime("_%Y%m%d_%H%M%S")   # never overwrite an earlier dive
    Path("runs").mkdir(exist_ok=True)
    video_path, log_path = Path("runs") / f"{name}_watch.mp4", Path("runs") / f"{name}_log.csv"

    writer = raw_writer = None
    count, people, started = 0, 0, time.perf_counter()
    try:
        with open(log_path, "w", newline="") as file:
            log = csv.writer(file)
            log.writerow(LOG_COLUMNS)
            while True:
                ok, frame = video.read()
                if not ok:
                    if live:
                        print("ERROR: camera stopped sending pictures")
                    break
                if live:   # a video file is already its own raw copy
                    if count % RAW_FRAMES == 0:
                        if raw_writer is not None:
                            raw_writer.release()
                        part = count // RAW_FRAMES
                        raw_writer = open_raw(Path("runs") / f"{name}_raw{part:02}.avi",
                                              fps, frame)
                    raw_writer.write(frame)   # first, so nothing below can lose it
                if args.simulate:
                    frame = degrade(frame, args.depth, args.distance, args.murk, seed=count)

                start = time.perf_counter()
                result = seeker(frame)
                ms = (time.perf_counter() - start) * 1000

                seconds = time.perf_counter() - started if live else count / fps
                log.writerow(log_row(count, seconds, result, cleaner, ms))
                file.flush()   # keep the log even if power is lost
                view = draw(result)
                if writer is None:
                    writer = open_writer(video_path, "mp4v", fps, view)
                writer.write(view)
                count += 1
                people += result.status == PERSON
                if args.show:
                    cv2.imshow("hydrosearch", view)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
    except KeyboardInterrupt:
        print("stopped")
    finally:
        video.release()
        for each in (writer, raw_writer):
            if each is not None:
                each.release()
        if args.show:
            cv2.destroyAllWindows()

    if count == 0:
        raise SystemExit(f"no frames could be read from {args.source}")
    print(f"{count} frames, person seen in {people}")
    print(f"saved {video_path} and {log_path}")
    if live:
        print(f"raw video: runs/{name}_raw*.avi")


if __name__ == "__main__":
    main()
