import numpy as np

from hydrosearch.vision.reader import CHANNELS, HIGH, LOW, local_contrast

ECHO, CONTRAST, VALID = (CHANNELS.index(name) for name in ("echo", "contrast", "valid"))
EVERY = 5           #NOTE: pictures
MOST, LEAST = 40, 10        #NOTE: kept pictures
SAME = 20           #NOTE: cells, 1 metre


#NOTE: only a still sonar
class Movement:
    def __init__(self):
        self.kept, self.count, self.usual = [], 0, None

    #NOTE: None until ready
    def __call__(self, made):
        inside, usual = made[VALID] > 0, self.usual
        echo = made[ECHO][inside]
        if self.count % EVERY == 0:
            self.kept = [*self.kept, echo][-MOST:]
            if len(self.kept) >= LEAST:
                self.usual = np.median(self.kept, axis=0)
        self.count += 1
        if usual is None:
            return None
        moved = made.copy()
        moved[ECHO][inside] = np.clip(echo - usual, LOW, HIGH)
        moved[CONTRAST] = local_contrast(moved[ECHO], made[VALID])
        return moved


def middles(boxes):
    return boxes[:, :2] + boxes[:, 2:4] / 2


#NOTE: keeps every raw box
def join(raw, moved):
    joined = raw.copy()
    extra = []
    for box in moved:
        far = np.hypot(*(middles(raw) - middles(box[None])).T)
        if len(raw) and far.min() < SAME:
            nearest = far.argmin()
            joined[nearest, 4] = max(joined[nearest, 4], box[4])
        else:
            extra.append(box)
    return np.concatenate([joined, np.array(extra, raw.dtype).reshape(-1, 5)])
