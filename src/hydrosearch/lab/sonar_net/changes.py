from dataclasses import replace

import cv2
import numpy as np

from hydrosearch.vision import reader

FAINTEST = 0.4      #NOTE: strength kept
ROUGHEST = 0.3      #NOTE: log echo
PATCH = 0.6         #NOTE: metres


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


#NOTE: before levelling
def random_steps(boxes, rng):
    keep = rng.uniform(FAINTEST, 1, len(boxes))
    amount = rng.uniform(0, ROUGHEST)
    return (reader.shrink, reader.average_beams,
            lambda ping: roughen(fade(ping, boxes, keep), amount, rng),
            reader.level_range, reader.level_beams)
