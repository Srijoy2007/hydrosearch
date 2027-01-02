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
   - [x] Step 1: train the old network with seeds 0, 1 and 2. 93.7%, 89.7% and 96.0% on UATD val at 1
         false alarm per 100 pictures without a person, but at most 0.08% in the lake.
   - [ ] Step 2: skipped for now. It was the metre grid with the old network. `vision/reader.py` is
         ready for the new one. Without this step we can't tell how much the reader alone helps.
   - [ ] Step 3: all files are written, and the network memorised 8 pictures. Now the first full
         run, about 3 hours: `python -m hydrosearch.lab.sonar_net.train --out runs/sonar_net0`.
         Then try it with `--no-settings`, because every person in train is at 1,200 kHz and every
         one in val and test at 720 kHz.
   - [ ] After that, try EchoRay's ideas (its PDF is in this folder), each compared on the same
         pictures: a layer that looks along the sonar's rays, YOLOX's early layers behind a gate that
         starts closed, and no range, blur or settings. The lake stays test only (decision 45).
   - [ ] Step 4: paste people and objects sideways. Step 5: `checker.py`, written but not
         scored.
   - [ ] Step 6: the lake once, then UATD test once.
4. [ ] More kinds of body pictures: other sessions, sonars and places. This matters most.
   - [x] `data/gather.py` downloads four open sets into `data/more_sonar`. See `results.md`.
   - [x] Readers (`vision/fans.py`), labels and library (`data/more_sonar.py`) for the new sets.
   - [x] Mark the divers in the swimmer videos. basin_gemini is left out (decision 91).
   - [ ] Find the range of `litter`.
   - [x] Movement, cluttered backgrounds, a 1 m score and a fixed number of epochs (decisions 92 to 96).
   - [ ] Movement while the sonar itself moves. Now it must stand still.
   - [ ] Find a new place with people on sonar for the final test. We have studied the lake too closely.
   - [x] Train with the swimmer videos and backgrounds: 8.8% on the lake after 14 epochs, worse.
   - [x] Short run with `--parts ray yolox blind`: 20.2% on the lake, not better than `sonar_net1`.
   - [ ] Leave out `basin_oculus` until it is marked again. Most marks are on a fixed object.
   - [x] Train again with them and compare on the same val pictures and lake day 1. Lake 25.1%,
         was 3.4%. UATD val 86.6%, was 91.9%. Still not ready.
5. [ ] Pictures of bare seabed. Every UATD picture has a person or an object in it.

### Ideas worth keeping
| Idea | Where | What to remember |
|---|---|---|
| Average several pings in a row | `reader.py` | Less speckle, but correct for the robot's movement first |
| Pre-train on unlabelled sonar | `train` | UXO first, then Marine Debris. Check licence and people first. Not the lake |
| Imitate speckle and missing beams | `changes` | Fading and an uneven background are done |
| Paste people and objects on new backgrounds | `changes` | Both, or the network learns "pasted = person" |
| Echo with shadow | `checker` | A hint only. A floating person may show no shadow |
| Several looks from different sides | the map | Add up chances, no fixed count |
| Camera helps label sonar | recordings | Record both in clear water, and check labels by hand |
| Ask Chalmers for their rescue sonar data | data | Submerged people and debris. No download found |

Left out: MVDR, autofocus and SAS need raw signals we don't have. Compressive sensing can invent
detail. CCA needs two sonars on the same spot.

## Anton: a possible open release
The sonar person finder, shared with everyone. Later, and only with data we may use.

1. [ ] Keep `sonar_net1` private. It learns from `victims` and `umdd` (decision 79).
2. [ ] Show it in the presentation, with its real scores and what it can't do yet.
3. [ ] Ask the `victims` and `umdd` authors for permission. Check the UATD and basin licences.
4. [ ] With funding: an imaging sonar, and our own recordings in several places. Written consent from
       everyone in them.
5. [ ] Train Anton from the start, only on our recordings and sets we may use.
6. [ ] Test it in a place it has never seen. Then publish it with its scores and a clear warning that
       it can miss people.

## Version B: more sensors
1. [ ] One message shape for every source: time, source, what it saw, how sure, position if known.
2. [ ] Replay fake sonar and depth messages through it.
3. [ ] Connect the ESP32 messages from `~/agradut/software/rov/protocol.py`.
4. [ ] Sonar bump detector: sonar notices, camera confirms.
5. [ ] Position, map and search lanes. See `design/`.
6. [ ] Main brain: combine camera and sonar. Try the camera as a teacher for the sonar net (CMHD),
   see `architecture.md`, "Camera and sonar combination". Needs paired recordings first.
7. [ ] 3D reconstruction, last. Clear water first.
