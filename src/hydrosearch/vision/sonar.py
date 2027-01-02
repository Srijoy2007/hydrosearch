
import cv2
import numpy as np

SIZE = 640          # the sonar model sees 640 x 640 pixels. The camera model sees 416 x 416
WIDTH = 512         # UATD pictures are 512 or 1024 columns wide for the same view
BRIGHTER = 5        # raw echoes are very dark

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
