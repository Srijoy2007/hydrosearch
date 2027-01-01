from dataclasses import dataclass
from functools import cache

import cv2
import numpy as np

COLUMNS = 512                       #NOTE: directions
LUMA = (0.114, 0.587, 0.299)        #NOTE: blue, green, red
STRETCH = np.log(256) / 255         #NOTE: keeps 0 to 255


#NOTE: tip bottom middle, reach = height
@dataclass(frozen=True)
class Fan:
    half_angle: float
    wide: float                     #NOTE: width / height
    colours: int | None = None
    decibels: bool = False          #NOTE: already compressed

    def read(self, photo):
        rows, width = photo.shape[:2]
        if abs(width / rows - self.wide) > 0.02:
            raise ValueError(f"not this sonar's fan: {photo.shape}")
        half = np.radians(self.half_angle)
        angle = ((np.arange(COLUMNS) + 0.5) / COLUMNS * 2 - 1) * half
        reach = np.arange(rows)[:, None] + 0.5
        xs = width / 2 + reach * np.sin(angle) - 0.5
        ys = rows - reach * np.cos(angle) - 0.5
        echo = strength(photo, self.colours)
        if self.decibels:
            echo = np.expm1(echo * STRETCH)
        return cv2.remap(echo, xs.astype(np.float32), ys.astype(np.float32), cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)

    def place(self, x, y):
        right, up = (x - 0.5) * self.wide, 1 - y
        return np.arctan2(right, up), np.hypot(right, up)


@cache
def ramp(colours):
    steps = np.arange(256, dtype=np.uint8)[None]
    return cv2.applyColorMap(steps, colours)[0] @ np.array(LUMA)


#NOTE: colour to echo
def strength(photo, colours):
    if colours is None:
        return (photo if photo.ndim == 2 else photo[..., 0]).astype(np.float32)
    light = photo.astype(np.float32) @ np.array(LUMA, np.float32)
    return np.interp(light, ramp(colours), np.arange(256)).astype(np.float32)


def full(half_angle):
    return 2 * float(np.sin(np.radians(half_angle)))


FANS = {"victims": Fan(65, full(65)),
        "umdd": Fan(65, full(65), cv2.COLORMAP_PINK),
        "basin_gemini": Fan(60, 2.0),
        "basin_oculus": Fan(30, full(30), cv2.COLORMAP_INFERNO),
        "tank_divers": Fan(23.05, full(23.05), decibels=True),
        "swimmers": Fan(20.4, full(20.4), decibels=True)}
