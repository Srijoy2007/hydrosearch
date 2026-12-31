"""Get a sonar picture ready for the sonar person finder.

The model learned from UATD pictures: every column is one direction, every row is one distance, and
the nearest row is at the top. Training and use must prepare pictures the same way, so both use this
file.

    photo = prepare(photo)                       # a UATD picture
    flat = unfan(uncolour(fan), columns, rows)   # a coloured fan, turned into the same layout
"""
import cv2
import numpy as np

SIZE = 640          # the sonar model sees 640 x 640 pixels. The camera model sees 416 x 416
WIDTH = 512         # UATD pictures are 512 or 1024 columns wide for the same view
BRIGHTER = 5        # raw echoes are very dark

CELL = 0.05                 # metres per grid cell
GRID = (512, 896)           # rows ahead, columns across: 25.6 m x 44.8 m
FAR = 25.0                  # metres. The range channel is 1 here
SMOOTH = 15                 # neighbouring rows that share one usual brightness
LEAST_SPREAD = 0.1          # stops a division by almost zero in rows with no echoes

# The fan in the German lake pictures, measured on the pictures: 932 x 514 pixels.
FAN_TIP = (466, 514)    # where the sonar is: middle of the bottom edge
FAN_REACH = 514         # pixels from the tip to the farthest echo
FAN_HALF = 65           # degrees from the middle to each side


def prepare(photo):
    """One width for every picture, so a person has the same shape, and brighter echoes."""
    photo = cv2.resize(photo, (WIDTH, photo.shape[0]), interpolation=cv2.INTER_AREA)
    return cv2.convertScaleAbs(photo, alpha=BRIGHTER)


def uncolour(photo):
    """Turn OpenCV's "inferno" colours back into echo strength, 0 to 255, in grey."""
    ramp = np.arange(256, dtype=np.uint8)[None]
    colours = cv2.applyColorMap(ramp, cv2.COLORMAP_INFERNO)[0].astype(np.int32)
    # Each colour stands for one strength. Take the strength whose colour is nearest.
    # NOTE: JPEG changes colours slightly, so an exact match is not possible. Working on the
    # colours that occur, not on every pixel, keeps this quick.
    codes = photo.reshape(-1, 3).astype(np.int32) @ [1 << 16, 1 << 8, 1]
    found, where = np.unique(codes, return_inverse=True)
    found = np.column_stack([found >> 16, found >> 8 & 255, found & 255])
    # Squared distance to all 256 colours, without the part that is the same for all of them.
    far = (colours ** 2).sum(axis=1) - 2 * found @ colours.T
    grey = far.argmin(axis=1).astype(np.uint8)[where].reshape(photo.shape[:2])
    return cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR)


def unfan(photo, columns, rows):
    """Flatten a fan into columns of direction and rows of distance, nearest at the top."""
    angles = np.radians(np.linspace(-FAN_HALF, FAN_HALF, columns, dtype=np.float32))
    reach = np.linspace(0, FAN_REACH, rows, dtype=np.float32)[:, None]
    xs = FAN_TIP[0] + reach * np.sin(angles)
    ys = FAN_TIP[1] - reach * np.cos(angles)
    return cv2.remap(photo, xs.astype(np.float32), ys.astype(np.float32), cv2.INTER_LINEAR)


def unfan_point(x, y, columns, rows):
    """Where a pixel of the fan ends up in the flattened picture."""
    right, up = x - FAN_TIP[0], FAN_TIP[1] - y
    angle = np.degrees(np.arctan2(right, up))
    return ((angle + FAN_HALF) / (2 * FAN_HALF) * (columns - 1),
            np.hypot(right, up) / FAN_REACH * (rows - 1))

def shrink(polar,reach):
    rows = min(len(polar),round(reach/CELL))
    return cv2.resize(polar.astype(np.float32),(polar.shape[1],rows),interpolation=cv2.INTER_AREA)

def level(polar):
#NOTE: how much each echo stands out from usual echo 
    y = np.log1p(polar.astype(np.float32))
    usual = np.median(y,axis=1,keepdims=True) 
    spread = np.median(np.abs(y-usual),axis=1,keepdims=True)
    usual,spread = (cv2.blur(v,(1,SMOOTH)) for v in (usual,spread))
    return np.clip((y-usual)/(1.4826*spread+LEAST_SPREAD),-3,8)

def grid():
#NOTE: range in meters and angle in radians
    rows , columns = GRID 
    ahead = (np.arange(rows,dtype=np.float32)[:,None]+0.5) * CELL 
    across = (np.arange(columns,dtype=np.float32)[None]+0.5-columns/2)*CELL 
    return np.hypot(across,ahead),np.arctan2(across,ahead)

def to_metres(polar,reach,half_angle):

    rows, beams = polar.shape
    r, angle = grid()
    half = np.radians(half_angle)
    row = r / reach * rows - 0.5                        # -0.5: a row's value sits in its middle
    beam = (angle + half) / (2 * half) * beams - 0.5
    echo = cv2.remap(polar.astype(np.float32), beam.astype(np.float32), row.astype(np.float32),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    valid = ((r <= reach) & (np.abs(angle) <= half)).astype(np.float32)
    return echo * valid, valid

def channels(polar,reach,half_angle,beams):
    echo, valid = to_metres(level(shrink(polar, reach)), reach, half_angle)
    r, _ = grid()
    beam_width = np.radians(2 * half_angle) / beams
    return np.stack([echo, r / FAR * valid, r * beam_width * valid, valid]).astype(np.float32)
