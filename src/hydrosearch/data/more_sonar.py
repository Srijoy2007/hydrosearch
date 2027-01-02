import csv
import json
import re
from functools import cache
from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np

from . import mark

VICTIM_TIP, VICTIM_REACH, VICTIM_HALF = 10, 0.77, 65    #NOTE: pixels, of height, degrees
VICTIM_RANGE = 5.3              #NOTE: guess, metres
GEMINI_STEP = 10 / 1206         #NOTE: metres per row
UMDD_RANGE, OCULUS_RANGE = 13.0, 10.0
NEAREST = 1.5                   #NOTE: metres
SEARCH = 1.0                    #NOTE: metres
BLUR = 0.2                      #NOTE: metres
BESIDE = 5                      #NOTE: pictures each side
FAN_SIDE = 0.5                  #NOTE: half width by reach
CLEAR = 1.5                     #NOTE: against the rest
MOST = 95                       #NOTE: percent of the rest
#NOTE: picture height: tip below, reach, metres
BLUEVIEW = {522: (0, 486, 10), 502: (0, 464, 9), 442: (0, 402, 7), 368: (0, 324, 5),
            714: (18, 714, 20), 692: (18, 690, 20)}     #NOTE: 20 is a guess
LITTER = ("aluminum tube", "fish net", "floating floor wood", "plastic deck", "pvc cone",
          "perforated deck", "pvc square", "vinyl", "wooden deck", "pvc blue square", "rope")


#NOTE: tip down, no margins
def cut_victim(photo, boxes):
    height, width = photo.shape[:2]
    reach = round(VICTIM_REACH * height)
    side = round(reach * np.sin(np.radians(VICTIM_HALF)))
    left = width // 2 - side
    fan = photo[VICTIM_TIP:VICTIM_TIP + reach, left:left + 2 * side][::-1]
    moved = [((x1 - left) / (2 * side), 1 - (y2 - VICTIM_TIP) / reach,
              (x2 - left) / (2 * side), 1 - (y1 - VICTIM_TIP) / reach) for x1, y1, x2, y2 in boxes]
    return fan, moved


def victims(data):
    source = data / "more_sonar/victims/FLS_Detection_Dataset"
    folder = data / "library/victims"
    folder.mkdir(parents=True, exist_ok=True)
    pictures, prints = [], []
    for path in sorted((source / "Annotations").glob("*.xml")):
        names, boxes = [], []
        for text in re.findall("<object>(.*?)</object>", path.read_text(), re.DOTALL):
            names.append(re.search("<name>(.*?)</name>", text)[1])
            boxes.append([float(re.search(f"<{side}>(.*?)</{side}>", text)[1])
                          for side in ("xmin", "ymin", "xmax", "ymax")])
        photo = cv2.imread(str(source / "JPEGImages" / f"{path.stem}.jpg"), cv2.IMREAD_GRAYSCALE)
        fan, boxes = cut_victim(photo, boxes)
        file = f"library/victims/{path.stem}.png"
        cv2.imwrite(str(data / file), fan)
        names = ["person" if name == "victim" else name for name in names]
        prints.append(small(fan))
        pictures.append({"file": file, "sensor": "sonar", "place": "victims", "split": "train",
                         "range": VICTIM_RANGE, "frequency": 1200, "beams": 512,
                         "labels": list(zip(names, boxes))})
    for picture, number in zip(pictures, scenes(prints)):
        picture["recording"] = f"victims {number:03d}"
    return pictures


def small(photo):
    y = np.log1p(cv2.resize(photo, (48, 32), interpolation=cv2.INTER_AREA).astype(np.float32))
    y = (y - y.mean()).ravel()
    return y / (np.linalg.norm(y) + 1e-6)


#NOTE: new scene, new number
def scenes(prints, alike=0.9):
    numbers = [0]
    for before, after in pairwise(prints):
        numbers.append(numbers[-1] + int(before @ after < alike))
    return numbers


#NOTE: half size, smooth
def soften(photo, reach):
    photo = cv2.resize(photo, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    grey = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return cv2.GaussianBlur(grey, (0, 0), BLUR * len(grey) / reach)


#NOTE: pixels of a fan
def brightest(grey, reach, near=None):
    rows, columns = grey.shape
    metre = rows / reach
    y, x = np.mgrid[:rows, :columns]
    far = np.hypot(x - columns / 2, rows - y)
    inside = (far > NEAREST * metre) & (far < rows * 0.98)
    around = inside
    if near is not None:
        away = np.hypot(x - near[0] / 2, y - near[1] / 2) / metre
        inside, around = inside & (away < SEARCH), inside & (away > SEARCH) & (away < 2 * SEARCH)
    if not inside.any():
        return None
    place = np.where(inside, grey, -1).argmax()
    row, column = divmod(int(place), columns)
    rest = around & (np.hypot(x - column, y - row) > SEARCH * metre)
    usual = np.median(grey[around])
    if grey[row, column] - usual < CLEAR * (np.percentile(grey[rest], MOST) - usual):
        return None
    return (column + 0.5) / columns, (row + 0.5) / rows


#NOTE: drops lonely jumps
def steady(places, reach):
    kept = []
    for i, place in enumerate(places):
        near = [p for p in places[max(i - BESIDE, 0):i + BESIDE + 1] if p]
        if place and len(near) > BESIDE:
            away = np.subtract(place, np.median(near, axis=0)) * (2 * reach * FAN_SIDE, reach)
            kept.append(place if np.hypot(*away) < SEARCH else None)
        else:
            kept.append(None)
    return kept


def point(place):
    return [("person", (*place, *place))] if place else []


#NOTE: umdd readme, part 7
def pinger(row, poses, columns, rows):
    pose = poses["12-" + row["day"][-2:]]
    away = np.array([float(row["pinger_x_m"]), float(row["pinger_y_m"]),
                     -float(row["pinger_z_m"])]) - pose["S"]
    turn = np.radians(pose["psi_deg"])
    ahead = away[0] * np.sin(turn) - away[1] * np.cos(turn)
    right = pose["mirror"] * (away[0] * np.cos(turn) + away[1] * np.sin(turn))
    reach, angle = np.linalg.norm(away) / UMDD_RANGE * rows, np.arctan2(right, ahead)
    return columns / 2 + reach * np.sin(angle), rows - reach * np.cos(angle)


def umdd(data):
    folder = data / "more_sonar/umdd"
    poses = json.loads((folder / "sonar_pose_tank_frame_by_day.json").read_text())
    with open(folder / "four_sensor_sets.csv", newline="") as file:
        sets = list(csv.DictReader(file))
    for row in sets:
        photo = cv2.imread(str(folder / row["sonar_image"]))
        rows, columns = photo.shape[:2]
        x, y = pinger(row, poses, columns, rows)
        far = np.hypot(x - columns / 2, rows - y) / rows * UMDD_RANGE
        place = brightest(soften(photo, UMDD_RANGE), UMDD_RANGE, (x, y)) if far > NEAREST else None
        yield {"file": f"more_sonar/umdd/{row['sonar_image']}", "sensor": "sonar",
               "place": "umdd tank", "split": "train", "recording": f"umdd {row['session']}",
               "range": UMDD_RANGE, "beams": 512,
               "frequency": 750 if row["sonar_frequency_mode"] == "750kHz" else 1200,
               "labelled": int(place is not None), "labels": point(place)}


def taken(folder):
    with open(folder / "samples.csv", newline="") as file:
        return {int(float(row["filename"])): float(row["sonar_timestamp"])
                for row in csv.DictReader(file)}


def basin_oculus(data):
    folder = data / "more_sonar/basin/basin-dataset-2"
    times = taken(folder)
    paths = sorted((folder / "sonar").iterdir(), key=lambda path: int(path.stem))
    #NOTE: the tank itself
    usual = np.median([soften(cv2.imread(str(path)), OCULUS_RANGE)
                       for path in paths[::len(paths) // 80 or 1]], axis=0)
    places = steady([brightest(soften(cv2.imread(str(path)), OCULUS_RANGE) - usual, OCULUS_RANGE)
                     for path in paths], OCULUS_RANGE)
    for path, place in zip(paths, places):
        yield {"file": str(path.relative_to(data)), "sensor": "sonar", "place": "dfki basin 2",
               "split": "train", "recording": "basin 2", "taken": times[int(path.stem)],
               "range": OCULUS_RANGE, "frequency": 2100, "beams": 512,
               "labelled": int(place is not None), "labels": point(place)}


#NOTE: nobody marked it
def basin_gemini(data):
    folder = data / "more_sonar/basin/basin-dataset-1"
    times = taken(folder)
    for path in sorted((folder / "sonar").iterdir()):
        rows = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE).shape[0]
        yield {"file": str(path.relative_to(data)), "sensor": "sonar", "place": "dfki basin 1",
               "split": "train", "recording": "basin 1", "taken": times[int(path.stem)],
               "range": rows * GEMINI_STEP, "frequency": 720, "beams": 256,
               "labelled": 0, "labels": []}


#NOTE: range unknown
def litter(data):
    folder = data / "more_sonar/litter"
    labels = folder / "annotations_navigation/polar_labels"
    for path in sorted((folder / "polar").rglob("*.png")):
        name = path.relative_to(folder / "polar")
        text = labels / name.with_suffix(".txt")
        boxes = []
        lines = text.read_text().splitlines() if text.exists() else []
        for line in filter(str.strip, lines):
            kind, x, y, w, h = map(float, line.split())
            boxes.append((LITTER[int(kind)], (x - w / 2, y - h / 2, x + w / 2, y + h / 2)))
        yield {"file": str(path.relative_to(data)), "sensor": "sonar", "place": "leixoes harbour",
               "split": "train", "recording": f"litter {name.parent}", "beams": 256,
               "frequency": float(name.parts[1].split("_")[0]), "labelled": int(text.exists()),
               "labels": boxes}


#NOTE: two pictures a second
def cut_videos(data, every=5):
    folder = data / mark.FOLDERS["swimmers"]
    folder.mkdir(parents=True, exist_ok=True)
    for path in sorted((data / "more_sonar/swimmers").glob("*.avi")):
        video, number = cv2.VideoCapture(str(path)), 0
        while video.grab():
            file = folder / f"{path.stem}_{number:05d}.png"
            if number % every == 0 and not file.exists():
                cv2.imwrite(str(file), video.retrieve()[1])
            number += 1
        video.release()


#NOTE: nearest jet colour
@cache
def jet_table():
    jet = cv2.applyColorMap(np.arange(256, dtype=np.uint8)[None], cv2.COLORMAP_JET)[0].astype(int)
    steps = np.arange(32) * 8 + 4
    colours = np.stack(np.meshgrid(steps, steps, steps, indexing="ij"), axis=-1)
    far = ((colours[..., None, :] - jet) ** 2).sum(axis=-1)
    return far.argmin(axis=-1).astype(np.uint8)


#NOTE: tip bottom middle
def cut_blueview(photo, half_angle, below, reach, place=None):
    height, width = photo.shape[:2]
    columns = round(2 * reach * np.sin(np.radians(half_angle)))
    left, top = (width - columns) / 2, height + below - reach
    blue, green, red = np.moveaxis(photo // 8, 2, 0)
    move = np.float32([[1, 0, -left], [0, 1, -top]])
    fan = cv2.warpAffine(jet_table()[blue, green, red], move, (columns, reach))
    if place:
        place = (place[0] * width - left) / columns, (place[1] * height - top) / reach
    return fan, place


def blueview(data, source, start, half_angle):
    cut_videos(data)
    folder = data / "library" / f"{source}_fans"
    folder.mkdir(parents=True, exist_ok=True)
    marks = mark.load(data / "marks/swimmers.csv")
    for files in mark.recordings("swimmers", data):
        recording = Path(files[0]).stem.rpartition("_")[0]
        if not recording.startswith(start):
            continue
        places = mark.fill(files, marks)
        for file in files:
            photo = cv2.imread(str(data / file))
            line = {"file": file, "sensor": "sonar", "split": "train", "recording": recording,
                    "place": f"{source} {recording.split('_')[1]}", "labelled": 0, "labels": []}
            if file in places and photo.shape[0] in BLUEVIEW:
                below, reach, metres = BLUEVIEW[photo.shape[0]]
                fan, place = cut_blueview(photo, half_angle, below, reach, places[file])
                cv2.imwrite(str(folder / Path(file).name), fan)
                line |= {"file": str((folder / Path(file).name).relative_to(data)),
                         "range": metres, "frequency": 900, "beams": 256,
                         "labelled": 1, "labels": point(place)}
            yield line


def tank_divers(data):
    return blueview(data, "tank_divers", "diver", 23.05)


def swimmers(data):
    return blueview(data, "swimmers", "swimmer", 20.4)


#NOTE: name, folder, maker
SETS = {"victims": ("victims", victims), "umdd": ("umdd", umdd),
        "basin_oculus": ("basin", basin_oculus), "basin_gemini": ("basin", basin_gemini),
        "litter": ("litter", litter), "swimmers": ("swimmers", swimmers),
        "tank_divers": ("swimmers", tank_divers)}
