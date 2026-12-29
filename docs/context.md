# Context

## The goal
Floods make water too muddy and dangerous for divers to search quickly. Agradut is a small tethered
robot that searches instead. HydroSearch is its software for finding people.

- **Version A, now:** one camera. Clean the picture, find a person, alert the driver.
- **Version B, later:** the same program with sonar, depth and position added as more sources.

## Where things are

| Place | What it holds |
|---|---|
| This repo | Person finding |
| `~/agradut-vision` | The earlier repo. Holds the real data folder that ours links to |
| `~/agradut/software` | Vehicle control core, simulator and Gazebo pool |
| `~/agradut/software/rov/protocol.py` | Messages to and from the ESP32. Version B starts here |
| `~/Agradut_v1_handoff` | CAD, electronics and vehicle documents |

## The vehicle (v1, a pool demo, not built yet)
- Raspberry Pi 5 for vision and search, ESP32 for depth, heading and safety, laptop for the driver.
- One USB camera, one single-beam sonar on a servo (65° each way), depth and tilt sensors.
- Software depth limit 3 m. Estimated running time 30 minutes.
- The sonar measures distance along one beam. It is **not** an imaging sonar.

## This computer
RTX 4050 with 6 GB, 14 GB memory, 16 processor threads.

## The data
11,302 prepared photos, split by whole scene:

| Split | Photos | Use |
|---|---|---|
| train | 7,445 | Learning |
| val | 1,143 | Choosing settings. VDD-C only, four scenes |
| test | 2,714 | Final score only |

They show mostly divers and swimmers. Missing: still, clothed people, close-up body parts, muddy
water, and our own camera.

## What a camera can and can't do
Contrast left = e^(-c x distance). Our working rule, an estimate to be tested in a tub, is that
c x distance must stay below about 4. With c = 4.8 / visibility:

| Visibility | Plan |
|---|---|
| Above about 2 m | Camera can search |
| 0.6 to 2 m | Sonar searches, camera confirms up close |
| Below 0.6 m | Sonar only |

Claim for the proof of concept: **works at 2 m visibility or better.** No software can recover a
signal that never reached the camera.

## Reading the HydroSearch manual
`reference/hydrosearch-manual.pdf` is a source of ideas, not a specification.

| It says | What we found |
|---|---|
| Imaging sonar and a 16 GB GPU | We have a single-beam sonar and 6 GB |
| Compression saves 80 to 95% | 19% in our quick test on made-up noisy sensor data |
| Stream under 10 Kbps, with H.264 video | Usable live video needs far more than 10 Kbps |
| YOLOv8-Nano | AGPL licence. We use YOLOX-Nano (Apache 2.0) |
| arXiv 2409.17345 is UW-3DGS | That number is SeaSplat |
| arXiv 2404.00471 is Z-Splat | That number is a photoacoustic imaging paper |
| arXiv 2412.01753 is wake-informed planning | That number is a paper on subsea operator interfaces |

Check every citation before using it in a presentation.
