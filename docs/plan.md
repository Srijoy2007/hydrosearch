# Plan

One step at a time. A step is done when its tests pass and the user can explain it.

## Version A: camera only

1. [ ] **`tune.py`: read `index.jsonl`.** It now looks for .txt labels and skips every photo.
2. [ ] **`pipeline.py`: one raw box matches one cleaned box.** It now drops one of two people who
       overlap by half or more.
3. [ ] **`tune.py`: compare fairly.** Try many score thresholds and compare people found at the
       same false-alarm rate.
4. [ ] **`quality.py`: honest trust score.** "Medium" views find fewer people than "low" ones. Until
       fixed, show "NOTHING SEEN: people may be missed" on every such view.
5. [ ] **Fix "nobody" photos that show the cameraman's hand** (decision 18). Must come before 6.
6. [ ] **Train YOLOX-Nano** on the train split.
7. [ ] Compare raw, cleaned and combined again with the trained model. Keep only what earns its cost.
8. [ ] Final score, once, on test. To beat: 0.541 AP50 on the drowning test. The 0.294 overall was
       measured on 1,500 of the 2,714 photos, so score the old model on all of them too.
9. [ ] Measure speed on the Raspberry Pi 5.
10. [ ] Tub test: marker, clay in measured steps, 20, 50 and 100 cm.

Steps 1 and 2 have a waiting test in `tests/test_known_gaps.py`.

## When the camera arrives
500 to 1,000 photos with a clothed dummy, about a third without it. A separate test day, and at least
30 separate passes over the dummy.

## Version B: more sensors
1. [ ] One message shape for every source: time, source, what it saw, how sure, position if known.
2. [ ] Replay fake sonar and depth messages through it.
3. [ ] Connect the ESP32 messages from `~/agradut/software/rov/protocol.py`.
4. [ ] Sonar bump detector: sonar notices, camera confirms.
5. [ ] Position, map and search lanes. See `design/`.
6. [ ] 3D reconstruction, last. Clear water first.
