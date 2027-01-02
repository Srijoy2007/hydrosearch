import cv2
import numpy as np

CELL = 0.1              #NOTE: metres
SPEED = 1.0             #NOTE: metres a second
MEMORY = 2.0            #NOTE: seconds
START, EVERY, MOST = 5, 5, 40       #NOTE: background pictures
APART = 7               #NOTE: cells between spots
NOTHING = -9


#NOTE: only a still sonar, moving people
class Follower:
    def __init__(self):
        self.kept, self.count, self.usual, self.flicker = [], 0, None, None
        self.trail, self.last = None, None

    #NOTE: strongest first: x, y, strength
    def __call__(self, echo, valid, seconds):
        size = (echo.shape[1] // 2, echo.shape[0] // 2)
        small = cv2.GaussianBlur(cv2.resize(echo, size, interpolation=cv2.INTER_AREA), (0, 0), 2)
        inside = cv2.resize(valid, size, interpolation=cv2.INTER_AREA) > 0.99
        inside = cv2.erode(inside.astype(np.uint8), np.ones((5, 5))) > 0
        inside[:8] = False
        spots = None
        if self.usual is not None:
            unusual = np.where(inside, (small - self.usual) / (self.flicker + 0.1), -5)
            self.trail = self.move(unusual.astype(np.float32), seconds - self.last)
            spots = strongest(np.where(inside, self.trail, NOTHING))
        self.last = seconds
        self.learn(small)
        return spots

    #NOTE: where it could have swum
    def move(self, unusual, passed):
        if self.trail is None:
            return unusual
        passed = min(passed, MEMORY)
        reach = max(1, int(np.ceil(SPEED * passed / CELL)))
        circle = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1, 2 * reach + 1))
        keep = np.exp(-passed / MEMORY)
        return (1 - keep) * unusual + keep * cv2.dilate(self.trail, circle)

    def learn(self, small):
        if self.count < 2 * START or self.count % EVERY == 0:
            self.kept = [*self.kept, small][-MOST:]
            if len(self.kept) >= START:
                self.usual = np.median(self.kept, axis=0)
                flicker = 1.4826 * np.median(np.abs(np.array(self.kept) - self.usual), axis=0)
                self.flicker = cv2.GaussianBlur(flicker.astype(np.float32), (0, 0), 3)
        self.count += 1


def strongest(trail, most=6):
    trail, spots = trail.astype(np.float32), []
    for _ in range(most):
        y, x = divmod(int(trail.argmax()), trail.shape[1])
        spots.append((x * 2 + 0.5, y * 2 + 0.5, float(trail[y, x])))
        cv2.circle(trail, (x, y), APART, NOTHING, -1)
    return np.array(spots, np.float32)


#NOTE: ahead of the second
def lead(spots):
    return float(spots[0, 2] - spots[1, 2]) if len(spots) > 1 else 0.0
