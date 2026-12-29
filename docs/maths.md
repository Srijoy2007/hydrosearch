# The maths, and why

## Water
`seen = J x t + A x (1 - t)`, with `t = e^(-c x distance)`

J is the true colour, A the haze colour, c the murkiness for each colour. Each metre removes the same
*fraction* of the remaining light, which is why it is `e`. Physics works on real light, so photo
values are raised to 2.2 first. **Distance** adds haze. **Depth** changes the colour of the sunlight.

## Colour correction
- `shift = max(0, average green - average colour)`
- `new = old + shift x (1 - old) x green`. It can't pass 1, because at most `1 - old` is added.
- `gain = average of all three / average of this colour`, kept between 0.5 and 2.5. This assumes a
  scene averages to grey, which fails when one real colour fills the view.

Rebuilt red is an estimate borrowed from green. Gain multiplies noise too. **Cleaning adds no
information**; it can only make a photo easier for the detector.

## Local contrast (CLAHE)
In each tile, `new = 255 x share of pixels at or below this level`. The clip limit holds noise down.
Used on lightness only, so colours aren't distorted.

## Smoothing
`correction = 0.9 x old + 0.1 x new`. After n frames `0.9^n` of the old value is left: 48% after 7,
10% after 22. Random flicker falls to about 23%.

## Lookup tables
New blue depends only on (old blue, green): 256 x 256 answers, worked out once. Same output. In our
test: 20.5 to 6.8 ms on one thread, and almost no gain on 16.

## Scoring
- **Recall:** people found / all people
- **Precision:** correct alerts / all alerts
- **IoU:** shared area of two boxes / their combined area
- Recall alone is useless: shouting "person" everywhere scores 100%. Compare at equal false alarms.

## Two views
If each view misses 20%, independent misses would give 4%. Both see the same scene, so expect
between 4% and 20%. False alarms can add up.

## How many tests are enough?
If n separate passes all succeed, the true miss rate is probably below `3 / n` (95%). 30 passes: 10%.
