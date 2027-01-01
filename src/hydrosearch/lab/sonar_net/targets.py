from dataclasses import dataclass

import numpy as np
import torch

from hydrosearch.lab.sonar_net.pictures import KINDS
from hydrosearch.vision import reader

STRIDE = 4                          #NOTE: grid cells
SPOT = reader.CELL * STRIDE         #NOTE: 0.2 metres
SHAPE = (reader.GRID[0] // STRIDE, reader.GRID[1] // STRIDE)
SMALLEST, LARGEST = 0.2, 0.6        #NOTE: spread, metres
POINT_SPREAD = 0.4                  #NOTE: metres
UNSURE = 0.85                       #NOTE: metres


@dataclass
class Targets:
    heat: torch.Tensor      #NOTE: kinds, rows, columns
    weight: torch.Tensor    #NOTE: 0 ignored
    boxes: torch.Tensor     #NOTE: grid cells
    has_box: torch.Tensor   #NOTE: rows, columns


def make(objects):
    objects = np.asarray(objects, np.float32).reshape(-1, 5)
    rows, columns = SHAPE
    heat = np.zeros((len(KINDS), rows, columns), np.float32)
    weight = np.ones_like(heat)
    boxes = np.zeros((4, rows, columns), np.float32)
    has_box = np.zeros(SHAPE, bool)
    nearest = np.full(SHAPE, np.inf, np.float32)
    across = (np.arange(columns, dtype=np.float32)[None] + 0.5) * SPOT
    ahead = (np.arange(rows, dtype=np.float32)[:, None] + 0.5) * SPOT
    centres = []
    for kind, left, top, right, bottom in objects:
        kind, point = int(kind), right <= left
        x, y = (left + right) / 2 * reader.CELL, (top + bottom) / 2 * reader.CELL
        row, column = min(int(y / SPOT), rows - 1), min(int(x / SPOT), columns - 1)
        far = np.hypot(across - x, ahead - y)
        if point:
            spread = POINT_SPREAD
            weight[kind][far < UNSURE] = 0
            #NOTE: others unlabelled
            weight[np.arange(len(KINDS)) != kind] = 0
        else:
            size = (right - left + bottom - top) / 2 * reader.CELL
            spread = np.clip(size / 4, SMALLEST, LARGEST)
            #NOTE: 3 x 3 spots
            near = np.zeros(SHAPE, bool)
            near[max(row - 1, 0):row + 2, max(column - 1, 0):column + 2] = True
            near &= far < nearest
            boxes[:, near] = np.array([left, top, right, bottom])[:, None]
            nearest[near] = far[near]
            has_box |= near
        heat[kind] = np.maximum(heat[kind], np.exp(-far ** 2 / (2 * spread ** 2)))
        centres.append((kind, row, column))
    #NOTE: exact peaks
    for centre in centres:
        heat[centre] = weight[centre] = 1
    return Targets(*(torch.from_numpy(part) for part in (heat, weight, boxes, has_box)))


def batch(objects):
    made = [make(some) for some in objects]
    return Targets(*(torch.stack([getattr(one, name) for one in made])
                     for name in ("heat", "weight", "boxes", "has_box")))
