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

## Is the lake's 0.2% a mistake of ours? 2026-12-31

Three checks on lake day 1 and UATD val, with `runs/sonar512` (old) and `runs/sonar_seed0` at epoch 19 or
later, still training. One-off scripts, not in the repo.

| Check | Result |
|---|---|
| Are the diver points in the right place? 9 pictures, by eye | Yes, each is on a bright echo |
| Does our fan conversion spoil pictures? 56 UATD val people, drawn as a lake-style fan and back | Old: 48 found before, 44 after. Seed 0: 50 before, 43 after |
| Does the model see divers but score them low? 100 lake pictures, scores down to 0.00001 | No. No box scores above about 0.001. At best 11 of 100 divers are inside any box |

- **We found no mistake big enough to explain it.** The conversion costs some people, not nearly all.
- By eye, UATD's bodies are small bright spots on black. The lake's diver is above a bright striped table.
  So a new kind of background is the likely reason, not proven.

## The issue: high scores on UATD, almost nothing in the lake, 2026-12-31

The same YOLOX-Nano, trained on UATD with three random starts (`runs/sonar_seed0` to `2`, `best.onnx`).
UATD val: 223 people, 1 false alarm per 100 empty pictures. Lake day 1: 1,193 pictures, each with a
diver, at most 0.1 false alarms each, best of the 10 ways of showing the picture.

| Model | UATD val | Lake |
|---|---|---|
| Old (`runs/sonar512`) | 88.8% (198) | 0.17% (2 divers) |
| Seed 0 | 93.7% (209) | 0% |
| Seed 1 | 89.7% (200) | 0% |
| Seed 2 | 96.0% (214) | 0.08% (1 diver) |

- **The model learned UATD, not people on sonar in general.** Never quote the UATD score without the lake.
- **UATD val is a narrow test.** 216 of its 223 people come from 4 groups of near-copies, all show a body
  model, and the best epoch was chosen on these same pictures. So these scores are optimistic.
- **Luck matters:** three random starts gave 89.7% to 96.0%.
- Likely causes, not tested one by one: another make of sonar, live divers and not a body model, and a
  bright striped table behind the diver. Flattening the fan did not help, so shape alone is not the cause.
- The lake has no empty pictures, so it can't give a normal false-alarm rate.

## The lake test froze the computer, 2026-12-31

A one-off script prepared pictures with 8 workers, faster than the GPU used them, and nothing made the
workers wait. All 1,193 would need about 22 GB, and this computer has 14 GB. That is the most likely
cause, not proven: the logs stop without an error. Only that run's output was lost.

The new script prepared 8 pictures at a time under a hard memory limit. It finished in 4 minutes with at
least 8.5 GB free at each check. **Long runs: small groups, a memory limit, and save along the way.**

## Does each step of the sonar reader help? 2026-12-31

311 people from UATD train, 15 groups of near-copies. "Stands out" is the brightest tenth of the person's
box against the 1.5 m around it, in spreads of that background. No val, test or lake person was used.

| Steps | Middle person | Weakest tenth | Worst group | Over 10% fainter |
|---|---|---|---|---|
| Distance only (before) | 7.48 | 4.04 | 3.92 | - |
| + average every beam | 7.57 | 4.15 | 4.04 | 0% |
| + correct each direction | 7.58 | 4.13 | 3.95 | 0% |
| Both, echo channel | 7.66 | 4.18 | 4.08 | 0% |
| Both, local contrast channel | **9.42** | **4.38** | **4.08** | 1% |

- **A small gain in the echo, a bigger one in local contrast.** This is not a detection score. Only
  training can show whether more people are found.
- The fixed vertical line in lake pictures fell from 0.64 to 0.34 above its neighbours, so about half is
  left.

## People are fainter in the lake than in UATD, 2026-12-31

186 UATD train people and 239 lake divers (day 1, val), after `vision/reader.py`. The brightest tenth of
a 1.2 m window around each one. The last column compares it with 8 random places in the same picture.

| Pictures | Faint (10%) | Middle | Bright (90%) | Brighter than random places |
|---|---|---|---|---|
| UATD | 3.38 | **5.65** | 6.69 | 99.5% |
| UATD with `changes.random_steps` | 1.99 | **3.25** | 5.08 | 98.6% |
| Lake | 2.85 | **3.33** | 4.26 | 99.0% |

- **Cause:** the lake's background is about twice as uneven (spread 0.25 against 0.14), and the reader
  divides by that spread. The lake's contrast really is lower, so the reader stays as it is.
- **Fix:** training fades every object to 40 to 100% and makes the background uneven. The limits were
  set before measuring. UATD now covers the lake's range.
- This matches brightness only. Whether it finds more divers is not known until the network is trained.

## Can the sonar network memorise 8 pictures? 2026-12-31

8 UATD train pictures, 5 with a person, 15 objects in all. No fading, 300 steps, 88 seconds.
Found means a score above 0.3.

| Step | Heatmap loss | Box loss | Objects found | People found | False alarms |
|---|---|---|---|---|---|
| 1 | 4.666 | 0.577 | 0 of 15 | 0 of 5 | 0 |
| 100 | 0.110 | 0.041 | 15 of 15 | 5 of 5 | 1 |
| 300 | 0.007 | 0.018 | **15 of 15** | **5 of 5** | **0** |

**The parts work together.** It was tested on the pictures it learned from, so this says nothing about
new pictures.

## More sonar pictures from other places, 2027-01-01

Found by searching Zenodo, GitHub, Hugging Face, Figshare and the web. `data/gather.py` downloads
them.
Counts are from the zips or the authors' own files. Only `victims` has been opened and looked at.

| Set | Pictures | Shows | Sonar | Labels | Licence |
|---|---|---|---|---|---|
| victims | 3,752 | 1,363 with a victim, the rest boats and planes | Oculus M1200d | Boxes | None stated |
| basin | 5,274 | Divers in a tank in Bremen | Gemini 720i, Oculus M1200d | None | CC BY 4.0 |
| umdd | 3,926 | A diver in a tank in Korea | Oculus M750d | Position from a pinger, no boxes | CC BY-NC 4.0 |
| litter | about 8,156 | Ten kinds of litter in a harbour in Portugal | Kongsberg M3 | Boxes | CC BY 4.0 |

- **About 21,100 pictures, 12,952 of them from the three sets with people.** They are video frames:
  96% of the victims are more than 0.95 alike to the picture before. There are far fewer scenes.
- `basin` is by the same team and partly the same sonar model as the lake, but another place. The
  lake stays out of training (decision 45).
- `basin` and `umdd` also hold camera pictures of the same moment, which "the camera teaches the
  sonar" needs (`architecture.md`).

Not taken: AquaScan-1K, SDVDs and Bath (side-scan sonar, another kind of picture), simulated sets,
and UXO (96 GB). LSOD, RGBS50 and UMOD are only on Baidu, which needs an account.

### Range and shape of the new sonars, 2027-01-01

| Set | Angle | Range | Where the range comes from |
|---|---|---|---|
| basin 2 | 60 degrees | 10 m | The team's table (zenodo.org/records/10373154), matched by time |
| umdd | 130 degrees | 13 m | Its own table |
| basin 1 | 120 degrees | 12, 10 or 7.5 m | Worked out: 1,448, 1,206 or 904 rows at the sonar's 8 mm step |
| victims | 130 degrees | About 5 m | **A guess** from body size: the middle box is 159 pixels long, taken as 1.7 m |
| litter | Unknown | Unknown | - |

The fan fitted 95% or more of the victim pictures' lit area in the seven largest size groups.

## Our own sonar network, first full run, 2027-01-01

`runs/sonar_net0`: 30 epochs on UATD train only. The best epoch is 5; later ones overfit (87.0% at 30).

| Test | Old YOLOs | Our network |
|---|---|---|
| UATD val, 1 false alarm per 100 empty pictures | 88.8 to 96.0% | 91.9% |
| Lake day 1, at most 0.1 false alarms per picture | 0 to 0.17% (0 to 2 of 1,193) | **3.44% (41)** |

The lake again, with the same boxes against a diver's place in another picture as the luck level:

| Lowest score | Divers found | Wrong picture | False alarms per picture |
|---|---|---|---|
| 0.03 | 3.4% | 0% | 0.03 |
| 0.024 | 5.7% | 0.1% | 0.10 |
| 0.01 | 24.1% | 1.3% | 0.97 |
| 0.002 | 70.7% | 9.5% | 9.3 |

- **It is not ready.** At the score limit chosen on UATD (0.37) it finds nobody in the lake.
- **But it reacts to divers.** The diver is the strongest box in 20% of pictures, against 1% by luck,
  and in the top three in 41%, against 4%. The scores are far too low.
- The 41 divers come from 15 separate moments in all four recordings.
- On UATD val, one recording still has 0% found.
- The saved model gives the same 91.9% on UATD val as in training, so it is loaded correctly.

## New sonar data ready for training, 2027-01-01

| Set | Pictures | Used for training | Why not the rest |
|---|---|---|---|
| UATD train | 6,093 | 6,048 | 45 near-copies of val |
| victims | 3,752 | 3,752 (1,363 with a victim) | - |
| umdd | 3,926 | 3,473 | No clear echo near the diver, or closer than 1.5 m |
| basin_oculus | 3,847 | 3,847 | - |
| basin_gemini | 1,427 | 0 | Nobody marked the diver |
| litter | 8,156 | 0 | Range unknown, so no true size |
| swimmers (28 videos, 2 pictures a second) | 2,200 | 0 | Not marked, range unknown |
| **All** | **29,401** | **17,120, of them 9,613 with a person** | |

Does the marking rule find the diver? One in eight umdd pictures, against the same distance in a wrong
direction:

| Distance | Marked | Marked in a wrong direction |
|---|---|---|
| Under 1.5 m, so not used | 62% | 62% |
| 1.5 to 3 m | 88% | 19% |
| 3 to 5 m | 95% | 7% |
| 5 to 7 m | 93% | 24% |
| 7 to 9 m | 79% | 18% |
| 9 to 11 m | 91% | 26% |

- basin_oculus: 321 of 321 marked, all 3.0 to 4.1 m ahead. A few of both sets were checked by eye.
- basin_gemini: at the five range changes where the scene stayed still, the pictures before and after match
  best (0.96 to 0.98) with the ranges we worked out.
- **Far fewer scenes than pictures.** basin_oculus is one recording and umdd is 17 in one tank.
- 0.458 s per step, 16.3 minutes per pass, 4.3 GB on the graphics card, 7 GB of memory left.

## Sonar network with the new data, 2027-01-01

`runs/sonar_net1`: the same network, trained on UATD, victims, umdd and basin_oculus (17,120 pictures).
Planned for 15 epochs, stopped after 8 because UATD val kept falling. Best epoch on UATD val: 2.

| Epoch | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| People found, UATD val | 18.8% | **86.6%** | 85.2% | 83.0% | 79.8% | 77.1% | 81.2% | 75.3% |

| | `sonar_net0`, UATD only | `sonar_net1`, new data too |
|---|---|---|
| UATD val, 1 false alarm per 100 empty pictures | **91.9%** | 86.6% |
| Lake day 1, at most 0.1 false alarms per picture | 3.44% (41 of 1,193) | **25.06% (299)** |
| Lake day 1, at the score limit chosen on UATD | 0% | **11.15% (133)**, 0.028 false alarms |
| Lake day 1, boxes against a diver in another picture | 0.1% | 0.08% (1) |

- **The new data helps in a new place:** about seven times as many lake divers, and not by luck.
- **It is still not ready.** It misses three of four divers in the lake.
- The 25% uses a score limit chosen on the same lake pictures, so it is optimistic. 11% is the fairer one.
- One seed each, and the runs differ in steps too, so the exact gain is uncertain.
- One UATD val recording still has 0% found.

## Swimmer videos marked, 2027-01-01

| | First marks, by the user | After Claude's corrections |
|---|---|---|
| Person | 223 | 417 |
| Nobody | 441 | 0 |
| Unsure | 96 | 343 |

- With the pictures in between filled in: **1,199 pictures with a person, from 17 of the 28 videos**.
- 197 of the user's 223 clicks were kept as they were. The first marks are in
  `data/marks/swimmers_first_try.csv`.
- 50 filled-in pictures, up to three per video, were checked by eye. All sat on or close to the person.
- The other 11 videos are left out. They show clouds, probably bubbles, or a cluttered tank.
- 1,195 are ready for training: 889 `tank_divers` and 306 `swimmers`. The range of one video doesn't fit
  the grid.

### How clearly people stand out, 60 pictures of each set

| Set | Echo at the person | 98% of the picture is below |
|---|---|---|
| UATD | 7.8 | 1.4 |
| basin_oculus | 4.5 | 1.3 |
| tank_divers | 7.4 (was 2.0) | 4.6, because of the tank wall |
| swimmers | 7.6 (was 2.3) | 1.0 |

### Cost of the EchoRay parts, batch of 8, without loading pictures

| Parts | Seconds per step | Graphics memory |
|---|---|---|
| None | 0.264 | 4.0 GB |
| ray | 0.352 | 4.6 GB |
| yolox | 0.297 | 4.6 GB |
| ray, yolox, blind | 0.387 | 5.3 GB |

Not trained yet, so we don't know if they help.

## Why does the network miss divers in the lake? 2027-01-01

Here a diver counts as found when a detection's middle is within 1 m. Usually the box must contain
the point, which is stricter, so don't mix the two. At most 0.1 false alarms per picture.

| Method | Pictures | Strongest spot is the diver | Found |
|---|---|---|---|
| `sonar_net0`, epoch 5 | every third, 398 | 21% | 5% |
| `sonar_net1`, epoch 2 (best on UATD val) | every third, 398 | 45% | 34% |
| `sonar_net1`, epoch 8 | every third, 398 | 57% | 35% |
| Brightest smoothed echo, no network | all 1,193 | 70% | 41% |
| The same, minus the recording's usual picture | all 1,193 | **85%** | **52%** |
| The same, minus the 40 pictures before | nearly all | 78% | 42% |

- **The network is worse than simply taking the brightest spot.**
- **Distance decides it.** `sonar_net1` at epoch 2 finds 77% at 3 to 4 m and 0% beyond 5 m. Beyond 5 m,
  48% of the divers are over a bright striped platform.
- **UATD val doesn't show how the lake does.** From epoch 2 to 8 it fell from 86.6% to 75.3%. On this third
  the lake stayed level, but on all 1,193 pictures (next section) it is mixed.
- A fixed object 3 m ahead on the left causes many of the false alarms.
- In 19 to 33% of the right detections the box misses the point, so the usual score counts them as wrong.
- Movement can't find a person who lies still, so it may only add to the network, never replace it.
- We have now studied these lake pictures closely. They are no longer a fair final test.

### Movement added to the saved networks, all 1,193 pictures, 2027-01-01

`vision/movement.py` subtracts the usual echo of the 40 pictures it kept. The network looks at the
picture and at what moved, and the boxes are joined. No network was trained again. At most 0.1 false
alarms per picture, with the score limit chosen on these same pictures, so all of it is optimistic.

| Network | Box contains the point | Middle within 1 m | Within 1 m, wrong picture |
|---|---|---|---|
| Epoch 2, still picture | 25.06% (299) | 30.26% (361) | 2.43% |
| Epoch 2, with movement | **47.69% (569)** | **62.95% (751)** | 0.67% |
| Epoch 8, still picture | 18.94% (226) | 31.27% (373) | 2.10% |
| Epoch 8, with movement | 35.29% (421) | 53.14% (634) | 0.84% |

- **Never quote 63% alone.** It needs a sonar that stands still and a person who moves. Someone lying
  still gets only the still-picture score, about 30%.
- It uses an easier rule than the 25.06%. By the old rule it is 47.69%.
- We built movement after studying these same pictures, so a new place must confirm it.

## The network with swimmer videos and cluttered backgrounds: worse, 2027-01-01

`runs/sonar_net2`: 18,315 pictures, no EchoRay parts, planned for 15 epochs and stopped after 14. Lake day 1,
all 1,193 pictures, at most 0.1 false alarms per picture, score limit chosen on the same pictures.

| Network | Box contains the point | Middle within 1 m | The same two with movement |
|---|---|---|---|
| `sonar_net1`, epoch 2 | 25.06% | 30.26% | 47.69%, 62.95% |
| `sonar_net2`, epoch 14 | **8.80% (105)** | **9.72% (116)** | 14.75%, 18.69% |

To find the cause, every fourth lake picture (299), still pictures only, middle within 1 m:

| `sonar_net2` epoch | 1 | 2 | 3 | 5 | 8 | 11 | 14 | `sonar_net1` epoch 2 |
|---|---|---|---|---|---|---|---|---|
| Found | 19% | 29% | 26% | 21% | 11% | 13% | 8% | 30% |

- **Long training is the cause we can see.** UATD val also fell, from 80.7% at epoch 3 to 66.8% at epoch 14.
- **It gets surer of wrong things.** The 30th highest false alarm scored 0.38 at epoch 2 and 0.55 at epoch 14.
  Many are on one fixed object, about 2 m to the right and 3 m ahead.
- At its best, the new data with backgrounds only equals `sonar_net1`. We can't say which of the two
  helps or hurts, because both changed at once.
- These epochs were compared on the lake, so a shorter run chosen from this is tuned on the lake.

## A short run with the three EchoRay parts, 2027-01-01

`runs/sonar_net3`: the same 18,315 pictures, `--parts ray yolox blind`, 4 epochs. Lake day 1, all 1,193
pictures, at most 0.1 false alarms per picture, score limit chosen on the same pictures.

| Network | Box contains the point | Middle within 1 m | The same two with movement |
|---|---|---|---|
| `sonar_net1`, epoch 2 | **25.06%** | **30.26%** | **47.69%, 62.95%** |
| `sonar_net2`, epoch 14 | 8.80% | 9.72% | 14.75%, 18.69% |
| `sonar_net3`, epoch 4 | 20.20% (241) | 23.39% (279) | 27.83%, 31.27% |

- Within 1 m in another picture (luck): 0.59%. UATD val: 65.5% at epoch 4, best 70.9% at epoch 3.
- **It doesn't beat `sonar_net1`.** The parts were used: the YOLOX gate opened to 0.15 on average.
- We can't say if the parts help or hurt. No run without them had the same pictures and 4 epochs.

## Most `basin_oculus` marks are wrong, found 2027-01-01

- 95% of the 3,847 marks sit in almost the same place. In 22 of 24 pictures the marked echo is about as
  bright as usual there, so the mark is on a fixed object. The diver is often beside it, unmarked.
- `sonar_net1`, `sonar_net2` and `sonar_net3` all learned from these marks.
