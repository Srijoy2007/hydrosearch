import argparse
import csv
from itertools import groupby, pairwise
from pathlib import Path

import cv2
import numpy as np

from .fetch import DATA

FOLDERS = {"swimmers": "library/swimmers",
           "basin_gemini": "more_sonar/basin/basin-dataset-1/sonar"}
EVERY = 3                   #NOTE: pictures
WIDEST, TALLEST = 1400, 800     #NOTE: window pixels
PLAYED = 12                 #NOTE: pictures
PAUSE = 120                 #NOTE: milliseconds
WINDOW = "mark"
KEYS = {ord("n"): "nobody", ord("u"): "unsure"}
HELP = "click: diver   n: nobody   u: unsure   p: play   b: back   esc: stop"


def recordings(source, data=DATA):
    files = sorted(str(path.relative_to(data)) for path in (data / FOLDERS[source]).iterdir())
    return [list(some) for _, some in groupby(files, lambda f: Path(f).stem.rpartition("_")[0])]


def load(path):
    if not path.exists():
        return {}
    with open(path, newline="") as file:
        return {row["file"]: (row["what"], float(row["x"]), float(row["y"]))
                for row in csv.DictReader(file)}


def save(path, marks):
    path.parent.mkdir(parents=True, exist_ok=True)
    half = path.with_name(path.name + ".new")
    with open(half, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("file", "what", "x", "y"))
        writer.writerows((name, *mark) for name, mark in sorted(marks.items()))
    half.replace(path)


#NOTE: always the last
def stops(files):
    return sorted({*range(0, len(files), EVERY), len(files) - 1})


#NOTE: marked nobody
def doubtful(todo, marks, names):
    return [(files, i) for files, i in todo
            if marks.get(files[i], ("",))[0] == "nobody" and any(n in files[i] for n in names)]


#NOTE: None is nobody
def fill(files, marks):
    places = {}
    for file in files:
        what, x, y = marks.get(file, ("unsure", 0, 0))
        if what != "unsure":
            places[file] = (x, y) if what == "person" else None
    known = [i for i, file in enumerate(files) if file in places]
    for first, last in pairwise(known):
        one, two = places[files[first]], places[files[last]]
        if last - first > EVERY or (one is None) != (two is None):
            continue
        for i in range(first + 1, last):
            if files[i] in marks:       #NOTE: marked unsure
                continue
            share = (i - first) / (last - first)
            places[files[i]] = None if one is None else tuple(
                (1 - share) * a + share * b for a, b in zip(one, two))
    return places


def picture(file, data=DATA):
    photo = cv2.imread(str(data / file))
    if photo is None:
        raise FileNotFoundError(data / file)
    zoom = min(WIDEST / photo.shape[1], TALLEST / photo.shape[0])
    photo = cv2.resize(photo, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_AREA)
    #NOTE: faint echoes
    return (255 * (photo / 255) ** 0.6).astype(np.uint8)


def draw(photo, text, mark):
    for line, words in enumerate((text, HELP)):
        cv2.putText(photo, words, (8, 20 + 22 * line), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)
    if mark and mark[0] == "person":
        height, width = photo.shape[:2]
        cv2.circle(photo, (round(mark[1] * width), round(mark[2] * height)), 14, (0, 255, 0), 1)
    return photo


def play(files, index):
    for file in files[max(0, index - PLAYED):index + PLAYED]:
        cv2.imshow(WINDOW, picture(file))
        cv2.waitKey(PAUSE)


#NOTE: one answer
def ask(files, index, text, mark):
    clicks = []
    cv2.setMouseCallback(WINDOW, lambda event, x, y, *_: clicks.append((x, y))
                         if event == cv2.EVENT_LBUTTONDOWN else None)
    photo = draw(picture(files[index]), text, mark)
    height, width = photo.shape[:2]
    cv2.imshow(WINDOW, photo)
    while True:
        key = cv2.waitKey(20) & 0xFF
        if clicks:
            x, y = clicks[0]
            return "person", round(x / width, 4), round(y / height, 4)
        if key in KEYS:
            return KEYS[key], 0, 0
        if key == ord("p"):
            play(files, index)
            clicks.clear()
            cv2.imshow(WINDOW, photo)
        elif key == ord("b"):
            return "back"
        elif key == 27 or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            return None


def main(arguments=None):
    parser = argparse.ArgumentParser(description="Mark the diver in sonar pictures by hand")
    parser.add_argument("source", choices=FOLDERS)
    parser.add_argument("--again", nargs="+", metavar="name",
                        help="ask again where you said nobody, in recordings with these names")
    args = parser.parse_args(arguments)
    path = DATA / "marks" / f"{args.source}.csv"
    marks = load(path)
    todo = [(files, i) for files in recordings(args.source) for i in stops(files)]
    if args.again:
        todo, at = doubtful(todo, marks, args.again), 0
    else:
        at = next((n for n, (files, i) in enumerate(todo) if files[i] not in marks), len(todo))
    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    while at < len(todo):
        files, i = todo[at]
        answer = ask(files, i, f"{at + 1} of {len(todo)}   {files[i]}", marks.get(files[i]))
        if answer is None:
            break
        if answer == "back":
            at = max(0, at - 1)
            continue
        marks[files[i]] = answer
        save(path, marks)
        at += 1
    cv2.destroyAllWindows()
    print(f"{at} of {len(todo)} done, {len(marks)} marks saved in {path}")


if __name__ == "__main__":
    main()
