"""Small made-up inputs shared by the tests."""
import numpy as np

BOX = np.array([[10, 10, 40, 80, 0.6]], np.float32)
FAR = np.array([[100, 10, 40, 80, 0.7]], np.float32)


def scene():
    """Large light and dark blocks, so there is real contrast to lose."""
    rng = np.random.default_rng(2)
    blocks = rng.integers(0, 256, (6, 8, 3), dtype=np.uint8)
    return blocks.repeat(20, axis=0).repeat(20, axis=1)
