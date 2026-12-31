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
7. [x] Compare raw, cleaned and combined again with the trained model. Raw 84.8%, combined 85.0%.
   - [ ] Decide: should the live program stop searching the cleaned picture? It would halve the work.
8. [x] Final score, once, on test: 0.849 AP50 overall, was 0.298. Drowning 0.679, was 0.540.
9. [ ] Measure speed on the Raspberry Pi 5.
10. [ ] Tub test: marker, clay in measured steps, 20, 50 and 100 cm.

## Before the first water test
1. [x] **`watch.py`: save the raw camera video**, so the test also gives us training footage.
2. [x] Browser view and a ZIP for a friend who doesn't program. Still
       to test: a real phone, and the Windows and Mac start buttons.
3. [ ] USB camera, waterproof housing, clothed dummy, marker.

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

## Sonar person finder
For an imaging sonar. The v1 robot's single-beam sonar can't use it.

1. [x] Train on UATD. 88.8% of people found in another session of the same dataset.
2. [x] Try it in a new place, the German lake. At most 0.2%, so it isn't ready.
3. [ ] Build a new network, `lab/sonar_net`. The design is the sonar plan PDF in this folder.
   - [x] Step 0: sort UATD into groups of near-copies, and save the sonar's settings.
   - [ ] Step 1: train the old network with seeds 0, 1 and 2 (`runs/sonar_seed0` to `2`). Shows how
         much of a score is luck. To beat: 88.8% at 1 false alarm per 100 pictures without a person.
   - [ ] Step 2: the metre grid with the old network. `vision/sonar.py` is ready, `train.py` is not.
   - [ ] Step 3: write `pictures`, `targets`, `network`, `losses`, `changes`, `train`, in that order.
         `score.py` is done. First check: it can memorise 8 pictures. Try it with and without FiLM,
         because every person in train is at 1,200 kHz and every one in val and test at 720 kHz.
   - [ ] Step 4: paste people and objects sideways. Step 5: `checker.py`.
   - [ ] Step 6: the lake once, then UATD test once.
4. [ ] More kinds of body pictures: other sessions, sonars and places. This matters most.
5. [ ] Pictures of bare seabed. Every UATD picture has a person or an object in it.

## Version B: more sensors
1. [ ] One message shape for every source: time, source, what it saw, how sure, position if known.
2. [ ] Replay fake sonar and depth messages through it.
3. [ ] Connect the ESP32 messages from `~/agradut/software/rov/protocol.py`.
4. [ ] Sonar bump detector: sonar notices, camera confirms.
5. [ ] Position, map and search lanes. See `design/`.
6. [ ] 3D reconstruction, last. Clear water first.
