# Results

Every end-to-end run, including the bad ones.

| Date | Model | Tested on | AP50 | Found | False alarms per photo | Notes |
|---|---|---|---|---|---|---|
| 2026-12-27 | YOLOX-Nano, ready-made, not trained by us | 600 random drowning-set photos | 0.674 | 58.8% | 0.17 | Score above 0.3. 44 ms a photo on the laptop processor. Some "false alarms" are the right person with the box stretched over the reflection |
| 2026-12-27 | YOLOX-Nano, ready-made | Drowning test: 577 photos, man in white | **0.541** | 48.9% | 0.20 | **The score to beat.** Same settings as above |
| 2026-12-27 | YOLOX-Nano, ready-made | Drowning train: 337 photos, man in dark | 0.900 | 83.1% | 0.06 | Shows how much easier he is to see |
| 2026-12-27 | YOLOX-Nano, ready-made | 1,500 random photos of the 2,714-photo test (both datasets) | **0.294** | 18.6% | 0.10 | **The new score to beat.** Divers in gear are much harder for it than swimmers |

## Does cleaning help? 2026-12-29

YOLOX-Nano, ready-made, on all 1,143 **validation** photos (1,782 people). Default cleaning, each
photo on its own. A person counts as found at IoU 0.5.

| View | Found at score 0.3 | False alarms per photo | Found at no more than 0.1 false alarms per photo |
|---|---|---|---|
| Raw | 17.5% | 0.106 | 16.9% |
| Cleaned | 22.2% | 0.141 | **19.4%** |
| Raw + cleaned | 24.5% | 0.196 | 18.6% |

A small gain. Combining was no better than cleaning alone. The last column's thresholds were picked on
these same photos.

Trust score, raw view: high 52.6% found, medium **9.8%**, low 15.9%. It doesn't predict misses yet.
Speed: 65 ms a frame on the laptop, both detector runs included.

## Does keeping both overlapping people help? 2026-12-29

Old and new `merge` on identical boxes: YOLOX-Nano, ready-made, all 1,143 validation photos (1,782
people), default cleaning.

| Merge | Found at score 0.3 | False alarms per photo | Found at no more than 0.1 false alarms per photo |
|---|---|---|---|
| Old | 433 (24.3%) | 0.193 | 19.1% |
| New | 434 (24.4%) | 0.194 | 19.1% |

Two extra boxes in total: one real person, one false alarm. This fixes a rare bug and doesn't raise the
score. Thresholds were picked on these same photos. This run differs slightly from the table above (24.5%
and 18.6% for raw + cleaned). We haven't found out why.

## Fair comparison with the new `tune.py`, 2026-12-29

YOLOX-Nano, ready-made, all 1,143 validation photos (1,782 people), nine cleaning settings. Each view
has its own score threshold, giving at most 0.1 false alarms per photo.

| View | Found | False alarms per photo | Score above |
|---|---|---|---|
| Raw | 16.9% | 0.094 | 0.32 |
| Cleaned, best setting | **20.3%** | 0.100 | 0.40 |
| Raw + cleaned, best setting | 20.1% | 0.098 | 0.48 |
| Cleaned, default setting | 19.6% | 0.096 | 0.39 |
| Raw + cleaned, default setting | 19.1% | 0.100 | 0.46 |

Best setting: `gain_max` 2.5, `clip_limit` 4.0 (default 2.0). Settings and thresholds were picked on these
same photos, so expect a little less on new ones. One scene, barbados_scuba_002, has 1,406 of the 1,782
people, so these numbers mostly describe that scene.

**The stricter threshold costs raw detections.** Going from raw at 0.32 to raw + cleaned (best) at 0.48
finds 97 new people and loses 40. `merge` never drops a raw box, but the higher threshold does.

## Can the picture tell us when people are missed? 2026-12-29

YOLOX-Nano, ready-made, raw view, score above 0.3, only photos with people. Train is a sample of about
100 photos per scene (1,236 photos, 2,329 people). Val is all 1,091 photos with people (1,782 people).

| Old level | Found, train | Found, val |
|---|---|---|
| High | 33% | 53% |
| Medium | 20% | 10% |
| Low | 8% (37 people) | 17% |

"Within a scene" is the middle value over scenes: the chance that a found person's photo measures higher
than a missed person's. 0.50 is a coin flip.

| Measurement | Train | Val |
|---|---|---|
| Trust score | 0.52 | 0.51 |
| Contrast | 0.55 | 0.61 |
| Brightness | 0.46 | 0.48 |
| Colour left | 0.49 | 0.53 |
| Edges | 0.49 | 0.51 |
| Local contrast | 0.52 | 0.61 |

**No.** The old score mostly told easy places from hard ones. New limits would not fix that, so we now
say only "usable" or "poor", and always warn that people may be missed.

## First training run, 2026-12-29

YOLOX-Nano, 7,266 training photos (drowning photos included), 30 epochs in about 40 minutes on the RTX
4050. Best epoch: 25. Scored on all 1,143 validation photos (1,782 people), saved model run by OpenCV.

| Most false alarms per photo | Ready-made, raw | Trained, raw | Trained, cleaned | Trained, raw + cleaned |
|---|---|---|---|---|
| 0.02 | 7.6% | **71.0%** | 45.9% | 69.6% |
| 0.05 | 12.6% | 80.3% | 54.9% | **80.6%** |
| 0.1 | 16.9% | **84.8%** | 60.5% | 84.4% |
| 0.2 | 22.8% | **87.5%** | 67.3% | 87.4% |

People found per scene at the 0.1 limit, raw view:

| Scene | People | Ready-made | Trained |
|---|---|---|---|
| barbados_scuba_002 | 1,406 | 122 | 1,197 |
| pool_flipper_001 | 164 | 95 | 138 |
| pool_scuba_001 | 89 | 25 | 59 |
| pool_swimmer_003 | 123 | 59 | 117 |

- **Cleaning now hurts, and combining adds nothing.** The model learned from uncleaned photos.
- **It often takes the divers' underwater robot for a person.** By eye, that is a common false alarm.
- About half of its 107 false alarms overlap a real person, with a box of the wrong size. A few others
  are real arms that nobody labelled.
- Val has the same kind of divers and gear as train, and we picked the epoch on it, so expect less on
  new water. This is not the final test score.

## Training with everyday photos added, 2026-12-29

The first trained model missed a clothed person at a desk. This run adds 3,824 COCO photos to the 7,266
underwater ones, half of them made to look underwater. 30 epochs, about 65 minutes. Best epoch: 29.
Scored with OpenCV on the raw view, at no more than 0.1 false alarms per photo.

| Model | Underwater (1,782 people) | Dry land (1,583 people) |
|---|---|---|
| Ready-made | 16.9% | **53.5%** |
| Trained on underwater photos | **84.8%** | 1.6% |
| Trained on both | **84.8%** | 36.9% |

Dry-land people found, by how much of the photo they fill:

| Size | People | Ready-made | Underwater only | Both |
|---|---|---|---|---|
| Under 1% | 641 | 20% | 0% | 4% |
| 1% to 12.5% | 574 | 69% | 0% | 46% |
| Over 12.5% | 368 | 89% | 7% | 79% |

- **It costs nothing underwater.** By scene it gains a few people in two and loses a few in two.
- **It still trails the ready-made model on land**, mostly on small, distant people.
- **Cleaning hurts it less:** 73.7% on cleaned photos, was 60.5%. Raw + cleaned gives 85.0%, only 0.2
  points more than raw, for about double the work.
- At a score of 0.5 it finds 84.4% underwater with 0.090 false alarms per photo, and 37.0% on land
  with 0.102.
- Both val sets helped pick the epoch, so these are not final test scores.

## A new place: the German lake, 2026-12-30

439 pictures from "dfki lake day 1", which no model of ours trained on. At most 0.1 false alarms per
photo. "Overlap" is how well a box must fit the true one to count.

| Model | Lake, overlap 0.5 | Lake, overlap 0.3 | Usual val, overlap 0.5 |
|---|---|---|---|
| Ready-made | 8.7% | 18.7% | 17.6% |
| Trained on underwater photos | 7.7% | 39.0% | 84.1% |
| Trained on underwater and everyday photos | **23.5%** | **67.2%** | **84.3%** |

- **Our 84.8% does not carry over to new water.** It usually finds the diver, but the box is too big or
  takes in the table.
- The everyday photos helped in a new place: 67.2% against 39.0%.
- "dfki lake day 2" was scored once too, before we settled its use as test: 7.1% at overlap 0.5 for the
  newest model. No setting was chosen from it.

## UATD's own test is not fair, 2026-12-30

About 9 in 10 of its test pictures (92% and 91%) look nearly the same as one of its training pictures
(similarity above 0.9). So we split by recording session, told apart by the speed of sound in the water.
Between our two sessions with bodies only 3 to 6% look alike (similarity above 0.95).

## Can we predict when the camera misses somebody? 2026-12-30

We added known amounts of murk (c x distance) to 678 held-back photos, and predicted misses in one scene
from the other four. A lower Brier score is better. Every look contains a person. "Cleared" means the
map would call the spot empty: chance below 3%, starting from 10%.

| Predict from | Brier | Looks cleared | Person there but cleared |
|---|---|---|---|
| Nothing: silence means empty | - | all | 69% |
| One fixed number | 0.221 | 0% | 0.0% |
| Murk x distance (c x r) and size | 0.124 | 19% | 5.2% |
| Contrast left in the picture and size | **0.096** | 21% | **3.5%** |

- **The first idea failed as planned.** Murk x distance alone was wrong for scenes that were hazy
  already: one pool fell to 11% found at c x r = 1, where the others kept 36 to 85%.
- **Contrast and size worked better.** On untouched photos alone, people cleared by mistake fell from
  25% to 10.2%. That is still too many. A cautious version gave 0.4%, but cleared only 15% of looks.
- The murk is simulated, and size was read from the true box. In real use it must come from the sonar's
  distance. A tub test has to confirm all of this.

## Sonar person finder: does one picture width help? 2026-12-30

YOLOX-Nano on UATD, 6,093 training pictures, 30 epochs each. Val is another recording session: 2,254
pictures, 223 people. At most 0.1 false alarms per picture. UATD's columns are 1,024 wide in most
training pictures and 512 in val, so the same person looked twice as wide in training.

| Model sees | Picture width | Best epoch, as logged | Last epoch, scored again |
|---|---|---|---|
| 416 x 416 | as stored | 69.1% (18) | 73.1% |
| 640 x 640 | as stored | 77.1% (7) | 51.1% |
| 640 x 640 | all 512 | **88.8%** (16) | **82.5%** |

- **One width helps.** Same settings otherwise: 82.5% against 51.1% at the last epoch.
- The logs used 0.05 as the lowest threshold. Most epochs never got near 0.1 false alarms with it, so
  the last column was scored again on 2026-12-31 with thresholds down to 0.002.
- **88.8% is optimistic.** It is the best of 30 epochs that jump between 36% and 89% after epoch 5,
  chosen on this same val set, and one session with 223 people is little to measure on.
- One run each, so we don't know how much is luck.

## The sonar model in a new place: the German lake, 2026-12-31

`runs/sonar512/best.onnx` on all 1,193 sonar pictures of "dfki lake day 1", each with a diver. Another
sonar, another lake. The labels are points, so a box that contains the point counts as found.

| Picture given to the model | Found, at most 0.1 false alarms each |
|---|---|
| Coloured fan, as stored | 0.0% |
| Flattened like UATD, 9 ways (5, 10 or 15 m, brightness x1, x2, x5) | 0.0% to 0.2% |

- **It does not work there.** At best 2 divers in 1,193. Allowing any number of false alarms doesn't
  help: it gives almost no boxes at all.
- **The test itself works.** The same rule finds 217 of the 223 people in UATD val.
- Likely reasons, not proven: a swimming diver above a striped table looks nothing like UATD's bodies,
  another make of sonar, and training pictures of bodies from one session only.
- The data doesn't state the sonar's range, and we worked out the fan's shape from the pictures.

## Raw, cleaned or both, with the trained model, 2026-12-31

The model trained on underwater and everyday photos, all 1,143 val photos (1,782 people). Cleaned views
use the best of nine settings, picked on these same photos.

| Most false alarms per photo | Raw | Cleaned | Raw + cleaned |
|---|---|---|---|
| 0.02 | 73.6% | 62.3% | **74.5%** |
| 0.05 | **79.3%** | 72.4% | 79.0% |
| 0.1 | 84.8% | 77.3% | **85.0%** |
| 0.2 | 87.5% | 80.0% | **87.7%** |

**Cleaning doesn't earn its cost.** Raw + cleaned is at most 0.9 points better and once worse, for about
double the work. These four scenes are fairly clear, so this says little about murky water.

## Final camera score, 2026-12-31

All 2,714 test photos, raw view. Model and thresholds were chosen on val before this ran. **Used once:
don't choose anything from it.** Made with `lab/final.py`.

| Photos | People | Ready-made AP50 | Trained AP50 | Ready-made found | Trained found |
|---|---|---|---|---|---|
| All 2,714 | 3,671 | 0.298 | **0.849** | 18.2% | **81.4%** |
| Drowning, 577 | 577 | 0.540 | **0.679** | 47.7% | **70.9%** |
| VDD-C, 2,137 | 3,094 | 0.249 | **0.880** | 12.7% | **83.4%** |

False alarms per photo: ready-made 0.102 (score above 0.32), trained 0.119 (score above 0.47).

- The ready-made drowning score agrees with the 0.541 from 2026-12-27.
- **It beats both scores to beat**, 0.541 and 0.294.
- **About 3 in 10 people in the drowning photos are still missed.**
- These are the same two datasets as in training, in other scenes. The lake (23.5%) says more about
  truly new water.

## The old sonar model under the new, stricter rule, 2026-12-31

`runs/sonar512/best.onnx` on UATD val, scored with `lab/sonar_net/score.py`. The rule is now 1 false
alarm per 100 pictures with nobody in them. This is the score the new network has to beat.

| False alarms allowed per empty picture | People found (of 223) | Measured, on 2,031 empty pictures |
|---|---|---|
| **0.01** | **88.8%** | 0.0098 |
| 0.02 | 88.8% | 0.0197 |
| 0.1 | 89.2% | 0.0793 |

Still the best of 30 epochs, chosen on this same val set, so it is optimistic.

## What is really inside UATD? 2026-12-31

From the label files of all 9,200 pictures, and from comparing the pictures with each other.

| Split | Pictures with a person | Frequency | Main groups of near-copies (20 or more) |
|---|---|---|---|
| train | 930 | all 1,200 kHz | 7: 293, 218, 141, 122, 74, 31, 29 |
| val | 223 | all 720 kHz | 4: 111, 48, 35, 22 |
| test | 276 | all 720 kHz | 4: 156, 48, 39, 29 |

- **No model of ours has trained on a person at 720 kHz**, the frequency of every person in val and test.
- Width follows frequency: 1,024 columns at 1,200 kHz, 512 at 720 kHz. The fan is always 120 degrees.
- **No group with a person in val or test is shared with train.** The people scores are not from copies.
- 8 groups without val or test people do cross splits: 955 train, 534 val and 21 test pictures. So the
  false-alarm rate on val may look a little better than it is.
- 223 val people are about 4 scenes, so small differences in score mean little.
- "Near-copy" means a likeness above 0.85. A stricter or looser limit gives other groups, so these are
  a guide, not UATD's true recordings.

The German lake sonar was set to 10 m, 1.2 MHz, 512 beams and a 130 degree fan in all four recordings
(zenodo.org/records/10373154, matched by time).

## The old sonar model without the near-copies, 2026-12-31

98 pictures that cross splits are left out: 45 of train and 53 of val, none with a person
(`lab/near_copies.txt`). Test is unchanged. `runs/sonar512/best.onnx` on the 2,201 val pictures left:

**88.8% of people (198 of 223) at 0.0096 false alarms per picture without a person.** The same as before.
Every UATD picture shows a person or an object, so this says nothing about false alarms on bare seabed.
