# Decisions

Every choice, why we made it, and what would change our mind. Newest at the bottom.

| # | Date | Decision | Why | Revisit when |
|---|---|---|---|---|
| 1 | 2026-12-27 | Phase 1 uses only open datasets. Our own photos are phase 2 | No hardware or dummy photos yet | Phase 1 has a trained, tested model |
| 2 | 2026-12-27 | Separate repo from the vehicle | Large data and training tools don't belong with the CAD and control code | Never, unless the two must be released together |
| 3 | 2026-12-27 | One class: person | A single photo can't reliably show drowning, and a rescuer needs to know about anyone underwater | We have video and need to rank several people |
| 4 | 2026-12-27 | Main data: Underwater Drowning Detection, version 2 | The only labelled set we found with people acting out drowning, filmed underwater | We find a set with still, clothed people |
| 5 | 2026-12-27 | That data stays private: not shared, not in git, no trained model released | Its page states no licence | The authors reply |
| 6 | 2026-12-27 | Start with YOLOX-Nano instead of YOLO11n | Apache 2.0 allows a closed product. YOLO11 is AGPL. We haven't chosen open or closed yet | We choose open source, or it scores too low |
| 7 | 2026-12-27 | Every download is checked against a fixed checksum | Results only mean something if everyone has the same data | Never |
| 8 | 2026-12-27 | Write a file, run everything, explain it, get approval, then start the next | The team must be able to explain every file | The team asks for bigger steps |
| 9 | 2026-12-27 | Ignore the dataset's own train/val split. Split by video segment | 65% of its test photos are within 5 video frames of a training photo, so its 97.5% score is mostly memory | Never |
| 10 | 2026-12-27 | Don't trust a score from this dataset alone. Also test on a second dataset from other places | It shows one pool and very few people, and nobody is lying on the floor | Phase 2 photos exist |
| 11 | 2026-12-27 | Add photos with nobody in them | Every photo here has exactly one person, so a model could learn to always answer "person" | Never |
| 12 | 2026-12-27 | Add VDD-C, using its photo and YOLO label files only | CC BY-SA 3.0, written consent, sea and pools, 23 named scenes, over 10,000 photos with nobody in them | We release a model: check what share-alike and credit require first |
| 13 | 2026-12-27 | Whole scenes go to one split. We ignore VDD-C's own split | Its split puts parts of the same scene in both train and test, for example barbados_scuba_007 and 011 | Never |
| 14 | 2026-12-27 | Drowning set: train on the man in dark shorts, test on the man in white | The untrained model scores 0.90 on dark and 0.54 on white. An easy test hides progress. Chosen before any training | Never. Changing the test later would make scores useless |
| 15 | 2026-12-27 | Keep 1 frame in 5 (drowning) and 1 in 10 (VDD-C), then drop still-identical ones | Neighbouring video frames teach nothing new and slow down training | Training needs more data |
| 16 | 2026-12-27 | Shrink photos to 640 pixels and read VDD-C straight from its zip | Saves about 8 GB. The laptop has 25 GB free | We train above 640 pixels |
| 17 | 2026-12-27 | Stop with an error when a dataset gives no labelled photos | VDD-C's folder layout was not what we assumed, and it was silently skipped. The test had the same wrong assumption | Never |
| 18 | 2026-12-27 | Open question: some "nobody" photos show the cameraman's own hand | About 3 of 18 checked by eye. It could teach the model to ignore a hand, which is dangerous in a rescue | Before the first training run |
| 19 | 2026-12-29 | New repo, `hydrosearch`, joining the data code from agradut-vision with the cleaning and pipeline code from `seeker_project` | One place for version A, with room for more sensors | Never |
| 20 | 2026-12-29 | `data` is a link to agradut-vision's folder | It is 11 GB and the disk has 32 GB free | agradut-vision is retired: move the data here |
| 21 | 2026-12-29 | Version A uses only the camera and claims 2 m visibility or better | Below that, too little light reaches the camera | The tub test gives a measured limit |
| 22 | 2026-12-29 | Cleaning uses no generated detail | AI could invent a person or erase one | Never |
| 23 | 2026-12-29 | Compare methods at the same false-alarm rate | Combining two views keeps every raw box, so at one threshold it nearly always looks better | Never |
| 24 | 2026-12-29 | Four folders: `data`, `vision`, `live`, `lab`, with one-way imports | The robot can run without the experiment code, and each part can be explained alone | Version B adds `sensors` |
| 25 | 2026-12-29 | One version number, in `__init__.py`, with a changelog and git tags | Every score can be traced to the code that made it | Never |
| 26 | 2026-12-29 | Prompt-to-action uses a real GR00T or pi model, built end to end. No dummy or rule-based stand-in | The user wants only real, working parts in this project | Never |
| 27 | 2026-12-29 | `merge` pairs the closest boxes first, and uses each box once | Two cleaned boxes could pair with one raw box, so one of two overlapping people vanished | Real footage shows one person often getting two boxes |
| 28 | 2026-12-29 | `tune` allows 0.1 false alarms per photo by default, and each view gets its own threshold | It matches our earlier results table. The old limit, 0.5, is one false alarm every two photos | The team decides how many false alarms a driver can handle |
| 29 | 2026-12-29 | The view is "usable" or "poor", never "high". The warning is part of the status text | No picture measurement we tried predicts which people are missed, so a higher grade would be a false promise | We have a trained model: measure again |
| 30 | 2026-12-29 | Save the raw camera video as MJPG in .avi at quality 95, a new file every 5,000 frames | When we stopped the program suddenly, the .avi could still be read and the .mp4 could not. The default writer compressed frames much harder (19 KB against 51 KB) | Disk space runs out on a dive |
| 31 | 2026-12-29 | Remove the HOG detector | It was a stand-in for people standing on land, and OpenCV 5 no longer has it | Never |
| 32 | 2026-12-29 | The browser view uses Python's own web server, and only this computer can reach it | Nothing more to install, and video of people stays private | The camera is on the robot and the picture comes up the tether |
| 33 | 2026-12-29 | A phone is live by cable with its port above the water, or records underwater and is searched after | Wi-Fi and Bluetooth stop working underwater, and a cable breaks a pouch's seal | We have a proper waterproof camera |
| 34 | 2026-12-29 | The shared ZIP holds only listed files | Private photos can't slip in by mistake | Never |
| 35 | 2026-12-29 | Training skips 179 of the 606 "nobody" training photos | Checked by eye, they show hands, fins, divers or faces, or a shape that might be one. Settles decision 18 | We label the people in them |
| 36 | 2026-12-29 | Copy the YOLOX 0.3.0 network into `lab/yolox`, and write our own training loop | The official package needs many old tools. Ours is one file we can explain | Never |
| 37 | 2026-12-29 | Train on the drowning photos too | The user's choice: a private college project. The rule against publishing that model stays | We want to share the model |
| 38 | 2026-12-29 | Training starts from the ready-made "person" detector | It starts at 17.0%, not at zero | Never |
| 39 | 2026-12-29 | Mix everyday COCO photos into training, half made to look underwater | After underwater training alone, the model found 1.6% of people on land. Flood victims wear clothes | We have real flood photos |
| 40 | 2026-12-29 | Use COCO's validation photos, one in five held back | The ready-made model never trained on them, so the dry-land score is fair. 1 GB, not 19 GB | We need more photos |
| 41 | 2026-12-29 | Keep the epoch with the best average of the two scores | One score alone would let the other skill fade | Never |
| 42 | 2026-12-30 | One SQLite file lists every picture. The pictures stay ordinary files | No server, one file, and training can ask for what it needs | Several people need it at once |
| 43 | 2026-12-30 | No MinIO | It would run in Docker here, but saves no disk space, and its free edition is no longer maintained | We store pictures on another computer |
| 44 | 2026-12-30 | Split the UATD sonar set ourselves, by recording session | Its own test pictures are nearly copies of its training ones | Never |
| 45 | 2026-12-30 | The German lake is never used for training: day 1 is val, day 2 is test | It shows how we do in a new place | We have our own water |
| 46 | 2026-12-30 | Predict misses from contrast left and size, not from murk x distance | It worked better in our test (docs/results.md) | The tub test disagrees |
| 47 | 2026-12-30 | Our code is public under Apache 2.0. Photos and trained models stay private | Others can build on it with credit, and it matches YOLOX | Never |
| 64 | 2026-12-30 | Every sonar picture is resized to 512 columns | UATD has 512 and 1,024 for the same view, so people had two shapes. Last epoch: 82.5% against 51.1% | We scale by distance and angle instead |
| 65 | 2026-12-31 | The sonar model sees 640 x 640, the camera model stays at 416 x 416 | The live program runs the camera model at 416. One shared number had changed both | We measure speed on the robot |
| 66 | 2026-12-31 | Sonar pictures are prepared in `vision/sonar.py`, for training and for use | Two copies would drift apart, and the model would see pictures it never learned from | Never |
| 67 | 2026-12-31 | Training tries score thresholds down to 0.002, not 0.05 | Most sonar epochs never got near the false-alarm limit, so they were not compared fairly | Never |
| 68 | 2026-12-31 | The sonar model is not ready for use, and its test split stays closed | It finds at most 0.2% of divers in a new lake | It works in a second place |

Numbers 48 to 63 are on the `console-screen` branch.
| 69 | 2026-12-31 | The database keeps the sonar's frequency, beams and near-copy group (`recording`) | Splits and training need them, and UATD's zips had been deleted | Never |
| 70 | 2026-12-31 | Pictures more than 0.85 alike share a group | At 0.8 half of train became one group, at 0.9 single scenes broke into many | A dataset names its recordings |
| 71 | 2026-12-31 | Leave out 98 pictures without a person whose near-copy is in another split | The model must not be tested on what it has studied. Test keeps all its pictures | The groups change |
