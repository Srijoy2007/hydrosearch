from dataclasses import replace

import cv2
import numpy as np

from hydrosearch.vision import reader

FAINTEST = 0.4      #NOTE: strength kept
ROUGHEST = 0.3      #NOTE: log echo
PATCH = 0.6         #NOTE: metres
SCENERY = 0.33      #NOTE: chance of each
HIDES = 0.3         #NOTE: of the person
TURN = 30           #NOTE: degrees each way


#NOTE: boxes in polar shares
def fade(ping, boxes, keep):
    y = np.log1p(ping.echo)
    rows, columns = y.shape
    usual = np.median(y, axis=1, keepdims=True)
    spread = 1.4826 * np.median(np.abs(y - usual), axis=1, keepdims=True)
    bright = (y - usual - 2 * spread).clip(0)       #NOTE: speckle stays
    lost = np.zeros_like(y)
    for (left, top, right, bottom), share in zip(boxes, keep):
        mask = np.zeros_like(y)
        mask[int(top * rows):int(np.ceil(bottom * rows)),
             int(left * columns):int(np.ceil(right * columns))] = 1 - share
        lost = np.maximum(lost, cv2.blur(mask, (5, 5)))     #NOTE: soft edge
    return replace(ping, echo=np.expm1(y - lost * bright))


#NOTE: uneven background
def roughen(ping, amount, rng):
    rows, columns = ping.echo.shape
    width = 2 * np.radians(ping.half_angle) * ping.reach / 2     #NOTE: middle distance
    small = rng.normal(0, amount, (max(2, round(ping.reach / PATCH)), max(2, round(width / PATCH))))
    patches = cv2.resize(small.astype(np.float32), (columns, rows), interpolation=cv2.INTER_CUBIC)
    return replace(ping, echo=np.expm1((np.log1p(ping.echo) + patches).clip(0)))


#NOTE: another real picture
def lay_over(ping, other, strength):
    rows, columns = ping.echo.shape
    angle = ((np.arange(columns) + 0.5) / columns * 2 - 1) * ping.half_angle
    column = (angle / other.half_angle + 1) / 2 * other.echo.shape[1] - 0.5
    column, row = np.meshgrid(column.astype(np.float32), np.arange(rows, dtype=np.float32))
    extra = cv2.remap(other.echo, column, row, cv2.INTER_LINEAR, borderValue=0)
    same = (np.median(ping.echo) + 1) / (np.median(other.echo) + 1)
    return replace(ping, echo=ping.echo + strength * same * extra)


#NOTE: person still visible
def buries(before, after, boxes):
    rows, columns = before.shape
    for left, top, right, bottom in boxes:
        part = (slice(int(top * rows), int(np.ceil(bottom * rows))),
                slice(int(left * columns), int(np.ceil(right * columns))))
        bright = np.percentile(before[part], 90) - np.median(before)
        if np.median(after[part] - before[part]) > HIDES * bright:
            return True
    return False


#NOTE: platform, grating, rubble
def add_structure(ping, rng, boxes=()):
    rows, columns = ping.echo.shape
    r = (np.arange(rows)[:, None] + 0.5) / rows * ping.reach
    angle = np.radians(((np.arange(columns) + 0.5) / columns * 2 - 1) * ping.half_angle)
    far, side = rng.uniform(0.2, 0.9) * ping.reach, rng.uniform(-0.8, 0.8) * angle[-1]
    x, y = r * np.sin(angle) - far * np.sin(side), r * np.cos(angle) - far * np.cos(side)
    turn, (long, wide) = rng.uniform(0, np.pi), rng.uniform(0.7, 2.5, 2)
    along, over = x * np.cos(turn) + y * np.sin(turn), y * np.cos(turn) - x * np.sin(turn)
    inside = (np.abs(along) < long) & (np.abs(over) < wide)
    stripes = 1 + rng.uniform(0, 0.8) * np.sin(2 * np.pi * along / rng.uniform(0.2, 0.6))
    speckle = rng.rayleigh(0.8, ping.echo.shape)
    light = np.expm1(rng.uniform(0.3, 1.5)) * (np.median(ping.echo) + 1)
    echo = (ping.echo + inside * stripes * speckle * light).astype(np.float32)
    return ping if buries(ping.echo, echo, boxes) else replace(ping, echo=echo)


def mirror_and_turn(ping, flip, turn):
    return replace(ping, echo=ping.echo[:, ::-1] if flip else ping.echo, turn=turn)


#NOTE: before levelling
def random_steps(boxes, rng, other=None, flip=False, turn=0.0):
    keep = rng.uniform(FAINTEST, 1, len(boxes))
    amount, strength = rng.uniform(0, ROUGHEST), rng.uniform(0.3, 1)
    steps = [reader.shrink, reader.average_beams,
             lambda ping: roughen(fade(ping, boxes, keep), amount, rng)]
    if other is not None:
        steps.append(lambda ping: lay_over(ping, other, strength))
    if rng.random() < SCENERY:
        steps.append(lambda ping: add_structure(ping, rng, boxes))
    return (*steps, reader.level_range, reader.level_beams,
            lambda ping: mirror_and_turn(ping, flip, turn))
