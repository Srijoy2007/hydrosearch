from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import cache

import cv2
import numpy as np

from hydrosearch.vision.fans import FANS
from hydrosearch.vision.sonar import FAN_HALF, FAN_REACH, FAN_TIP, uncolour, unfan

CELL = 0.05             #NOTE: metres
GRID = (512, 896)       #NOTE: ahead, across
FAR = 25.0              #NOTE: metres
SMOOTH = 15             #NOTE: rows
LEAST_SPREAD = 0.1
LOW, HIGH = -3, 8
GUARD, AROUND = 41, 81  #NOTE: cells
CHANNELS = ("echo", "contrast", "range", "blur", "valid")


#NOTE: rows distance, columns direction
@dataclass(frozen=True)
class Ping:
    echo: np.ndarray
    reach: float
    half_angle: float
    beams: int
    turn: float = 0.0       #NOTE: degrees right


@dataclass(frozen=True)
class Sonar:
    read: Callable
    place: Callable
    half_angle: float


#NOTE: UATD
def read_uatd(photo):
    return photo if photo.ndim == 2 else photo[..., 0]


def place_uatd(x, y):
    return np.radians((2 * x - 1) * 60), y


#NOTE: German lake
def read_lake(photo):
    if photo.shape != (FAN_TIP[1], 2 * FAN_TIP[0], 3):
        raise ValueError(f"not a lake fan picture: {photo.shape}")
    return unfan(uncolour(photo)[..., 0], 512, FAN_REACH)


def place_lake(x, y):
    right, up = (2 * x - 1) * FAN_TIP[0], (1 - y) * FAN_TIP[1]
    return np.arctan2(right, up), np.hypot(right, up) / FAN_REACH


SONARS = {"uatd": Sonar(read_uatd, place_uatd, 60),
          "diver_sonar": Sonar(read_lake, place_lake, FAN_HALF), **FANS}


def find_sonar(source):
    if source not in SONARS:
        raise ValueError(f"no reader for {source!r}, only {sorted(SONARS)}")
    return SONARS[source]


def open_ping(photo, source, reach, beams):
    sonar = find_sonar(source)
    if not reach or not beams:
        raise ValueError("the sonar's range and number of beams must be known")
    if reach > GRID[0] * CELL:
        raise ValueError(f"{reach} m does not fit the grid of {GRID[0] * CELL} m")
    return Ping(sonar.read(photo).astype(np.float32), reach, sonar.half_angle, beams)


#NOTE: one row per cell
def shrink(ping):
    rows = min(len(ping.echo), round(ping.reach / CELL))
    size = (ping.echo.shape[1], rows)
    return replace(ping, echo=cv2.resize(ping.echo, size, interpolation=cv2.INTER_AREA))


#NOTE: every beam
def average_beams(ping):
    rows, columns = ping.echo.shape
    r = (np.arange(rows) + 0.5) / rows * ping.reach
    step = np.radians(2 * ping.half_angle) / columns
    side = ((CELL / (r * step) - 1) / 2).clip(0).astype(int)[:, None]
    middle = np.arange(columns)[None]
    first, last = (middle - side).clip(0), (middle + side + 1).clip(max=columns)
    total = np.pad(np.cumsum(ping.echo, axis=1, dtype=np.float64), ((0, 0), (1, 0)))
    summed = np.take_along_axis(total, last, 1) - np.take_along_axis(total, first, 1)
    return replace(ping, echo=(summed / (last - first)).astype(np.float32))


#NOTE: distance fading
def level_range(ping):
    y = np.log1p(ping.echo)
    usual = np.median(y, axis=1, keepdims=True)
    spread = np.median(np.abs(y - usual), axis=1, keepdims=True)
    usual, spread = (cv2.blur(v, (1, SMOOTH)) for v in (usual, spread))
    return replace(ping, echo=(y - usual) / (1.4826 * spread + LEAST_SPREAD))


#NOTE: fixed lines
def level_beams(ping):
    return replace(ping, echo=ping.echo - np.median(ping.echo, axis=0, keepdims=True))


STEPS = (shrink, average_beams, level_range, level_beams)


@cache
def grid():
    rows, columns = GRID
    ahead = (np.arange(rows, dtype=np.float32)[:, None] + 0.5) * CELL
    across = (np.arange(columns, dtype=np.float32)[None] + 0.5 - columns / 2) * CELL
    return np.hypot(across, ahead), np.arctan2(across, ahead)


def to_metres(ping):
    rows, columns = ping.echo.shape
    r, angle = grid()
    angle = angle - np.radians(ping.turn)
    half = np.radians(ping.half_angle)
    row = r / ping.reach * rows - 0.5       #NOTE: cell middle
    column = (angle + half) / (2 * half) * columns - 0.5
    echo = cv2.remap(ping.echo, column.astype(np.float32), row.astype(np.float32),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    valid = ((r <= ping.reach) & (np.abs(angle) <= half)).astype(np.float32)
    return np.clip(echo, LOW, HIGH) * valid, valid


#NOTE: against surroundings
def local_contrast(echo, valid):
    def ring(values):
        outer, inner = (cv2.boxFilter(values, cv2.CV_64F, (n, n), normalize=False,
                                      borderType=cv2.BORDER_CONSTANT) for n in (AROUND, GUARD))
        return outer - inner
    count = ring(valid).clip(1)
    mean = ring(echo) / count
    spread = np.sqrt((ring(echo * echo) / count - mean ** 2).clip(0))
    return np.clip((echo - mean) / (spread + LEAST_SPREAD), LOW, HIGH) * valid


#NOTE: whole pipeline
def read(photo, source, reach, beams, steps=STEPS):
    ping = open_ping(photo, source, reach, beams)
    for step in steps:
        ping = step(ping)
    echo, valid = to_metres(ping)
    r, _ = grid()
    beam_width = np.radians(2 * ping.half_angle) / ping.beams
    return np.stack([echo, local_contrast(echo, valid), r / FAR * valid,
                     r * beam_width * valid, valid]).astype(np.float32)


#NOTE: shares to cells
def to_cells(x, y, source, reach, flip=False, turn=0.0):
    angle, share = find_sonar(source).place(np.asarray(x), np.asarray(y))
    angle = (-angle if flip else angle) + np.radians(turn)
    r = share * reach
    return r * np.sin(angle) / CELL + GRID[1] / 2, r * np.cos(angle) / CELL


#NOTE: for fading
def box_to_beams(box, source, half_size=0.0):
    left, top, right, bottom = box
    x, y = np.meshgrid(np.linspace(left, right, 9), np.linspace(top, bottom, 9))
    sonar = find_sonar(source)
    angle, share = sonar.place(x, y)
    column = (np.degrees(angle) / sonar.half_angle + 1) / 2
    side = np.degrees(half_size / max(share.min(), half_size, 0.01)) / (2 * sonar.half_angle)
    made = (column.min() - side, share.min() - half_size, column.max() + side,
            share.max() + half_size)
    return tuple(np.clip(made, 0, 1).tolist())


def box_to_cells(box, source, reach, flip=False, turn=0.0):
    left, top, right, bottom = box
    x, y = np.meshgrid(np.linspace(left, right, 33), np.linspace(top, bottom, 33))
    across, ahead = to_cells(x, y, source, reach, flip, turn)
    return np.array([across.min(), ahead.min(), across.max(), ahead.max()], np.float32)
