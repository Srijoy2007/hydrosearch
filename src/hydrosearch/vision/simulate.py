"""Make a dry-land photo look as if it was taken underwater.

    python -m hydrosearch.vision.simulate photo.jpg --depth 5 --distance 2 --murk 0.3

For each colour:   seen = J * t + A * (1 - t)
    J = light leaving the object, after sunlight has travelled down `depth`
    t = exp(-loss * distance), the fraction that survives the trip to the camera
    A = colour of the water itself (the veil that hides distant things)

The loss numbers are plausible starting values, NOT measurements. Replace them
once you have real footage. Nothing moves, so person boxes remain valid.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from hydrosearch.vision.clean import apply, estimate

# Light lost per metre, in blue, green, red order.
CLEAR_LOSS = np.array([0.05, 0.07, 0.35], dtype=np.float32)
# Extra loss at murk = 1. Mud and algae absorb blue strongly, so water turns green.
MURK_LOSS = np.array([0.90, 0.60, 0.75], dtype=np.float32)

GAMMA = 2.2
VEIL_BRIGHTNESS = 0.5
TARGET_BRIGHTNESS = 0.2   # average the camera's auto-exposure aims for
MAX_EXPOSURE = 8.0


def degrade(photo, depth=5.0, distance=2.0, murk=0.3, noise=0.005, seed=0):
    """depth and distance in metres, murk from 0 (clear) to 1 (very murky)."""
    # Photo files store gamma-encoded values. Light physics needs real light.
    light = (photo.astype(np.float32) / 255.0) ** GAMMA

    loss = CLEAR_LOSS + murk * MURK_LOSS
    sunlight = np.exp(-loss * depth)        # what is left of each colour down here
    t = np.exp(-loss * distance)            # what survives from object to camera
    veil = VEIL_BRIGHTNESS * sunlight

    seen = light * sunlight * t + veil * (1.0 - t)

    # Particles scatter light sideways, which softens edges.
    sigma = murk * distance * photo.shape[1] / 1000.0
    if sigma > 0.1:
        seen = cv2.GaussianBlur(seen, (0, 0), sigma)

    # Auto-exposure brightens a dark scene. Noise is added relative to the sensor,
    # before brightening, so dark scenes come out grainier, as on a real camera.
    exposure = min(MAX_EXPOSURE, TARGET_BRIGHTNESS / max(float(seen.mean()), 1e-6))
    rng = np.random.default_rng(seed)       # same seed = same photo, every time
    seen = seen + rng.normal(0.0, noise, seen.shape)
    seen = np.clip(seen * exposure, 0.0, 1.0)

    return np.rint(seen ** (1.0 / GAMMA) * 255.0).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description="Simulate an underwater photo")
    parser.add_argument("photo")
    parser.add_argument("--depth", type=float, default=5.0)
    parser.add_argument("--distance", type=float, default=2.0)
    parser.add_argument("--murk", type=float, default=0.3)
    args = parser.parse_args()

    photo = cv2.imread(args.photo)
    if photo is None:
        parser.error(f"cannot read photo: {args.photo}")

    wet = degrade(photo, args.depth, args.distance, args.murk)
    cleaned = apply(wet, estimate(wet))

    out = Path("runs") / f"{Path(args.photo).stem}_simulated.png"
    out.parent.mkdir(exist_ok=True)
    if not cv2.imwrite(str(out), np.hstack([photo, wet, cleaned])):
        parser.error(f"cannot save: {out}")
    print(f"saved {out}  (original | underwater | cleaned)")


if __name__ == "__main__":
    main()
