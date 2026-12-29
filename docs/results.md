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
