# Plan

One step at a time. A step is done when its tests pass and the user can explain it.

## Version A: camera only

1. [x] **`tune.py`: read `index.jsonl`.** It used to look for .txt labels and skip every photo.
2. [x] **`pipeline.py`: one raw box matches one cleaned box.** It used to drop one of two people who
       overlap by half or more.
3. [x] **`tune.py`: compare fairly.** It tries many score thresholds and compares people found at the
       same false-alarm rate.
4. [x] **`quality.py`: honest trust score.** No picture measurement predicts misses, so it says only
       "usable" or "poor", and every status without a person says "people may be missed".
5. [x] **Skip "nobody" photos that show a person** (decision 35).
6. [x] **Train YOLOX-Nano** on the train split. 84.8% of people found in val, was 17.0%.
   - [x] Train again with everyday photos added. Still 84.8% in val; dry land 36.9%, was 1.6%.
7. [ ] Compare raw, cleaned and combined again with the trained model. Keep only what earns its cost.
8. [ ] Final score, once, on test. To beat: 0.541 AP50 on the drowning test. The 0.294 overall was
       measured on 1,500 of the 2,714 photos, so score the old model on all of them too.
9. [ ] Measure speed on the Raspberry Pi 5.
10. [ ] Tub test: marker, clay in measured steps, 20, 50 and 100 cm.

## Before the first water test
1. [x] **`watch.py`: save the raw camera video**, so the test also gives us training footage.
2. [x] Browser view and a ZIP for a friend who doesn't program. Still
       to test: a real phone, and the Windows and Mac start buttons.
3. [ ] USB camera, waterproof housing, clothed dummy, marker.

## The desktop app, for the show
In `app/`. See its README to start it.

1. [ ] **The window.** Starts Python, plays a camera or video, and closes with its files saved.
2. [ ] The dive screen from the designs: timeline, sightings, answer buttons, help and keys.
3. [ ] 3D view, showing a real splat made from our own video.
4. [ ] One installer with Python inside, and a full rehearsal with Wi-Fi off.

## Prompt to action: GR00T or pi
Built end to end with the real model. No stand-in policy at any point.

1. [ ] Choose the model: check licence, GPU memory and how each takes a new robot's actions.
2. [ ] Get a GPU big enough to fine-tune and run it. This laptop's 6 GB is unlikely to be enough.
3. [ ] Record real driving: photo, sensors, prompt and the driver's four stick values together.
4. [ ] Fine-tune the model on those recordings.
5. [ ] Run it end to end: typed prompt, model, speed and time limits, vehicle. Stop key always works.

## When the camera arrives
500 to 1,000 photos with a clothed dummy, about a third without it. A separate test day, and at least
30 separate passes over the dummy.

## Version B: more sensors
1. [ ] One message shape for every source: time, source, what it saw, how sure, position if known.
2. [ ] Replay fake sonar and depth messages through it.
3. [ ] Connect the ESP32 messages from `~/agradut/software/rov/protocol.py`.
4. [ ] Sonar bump detector: sonar notices, camera confirms.
5. [ ] Position, map and search lanes. See `design/`.
6. [ ] 3D reconstruction, last. Clear water first. Target: a dense, measured map of a real place,
       like a harbour-wall survey, from camera and sonar together (Gaussian splatting).
   - [ ] First: overlapping camera video of a pool or wall, a splat made from it, and its size
         checked against a tape measure.
   - [ ] Then sonar. Our single-beam sonar gives one distance at a time, too few for this map.
         It needs an imaging or multibeam sonar, and the robot's position for every reading.
