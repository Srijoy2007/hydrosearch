# AI architecture for the final robot

A draft for the version with an imaging sonar and a GPU. It builds on the diagrams in `design/`.
For now everything runs on one computer. The robot only sends sensor data and receives commands.

## The idea
Each sensor has its own finder. The finders never talk to each other. They all write what they saw
into one shared map, and everything else reads the map.

```mermaid
flowchart LR
    subgraph SENSE[1 Sense]
        cam[Camera]
        son[Imaging sonar]
        nav[Depth, tilt, heading]
    end
    subgraph SEE[2 See]
        view[View check]
        camai[Camera person finder<br/>AI]
        sonai[Sonar person finder<br/>AI]
        pos[Position estimate]
    end
    subgraph REMEMBER[3 Remember]
        track[Tracker]
        map[(Shared map<br/>solid? searched? person?)]
    end
    subgraph DECIDE[4 Decide]
        search[Search planner]
        route[Route planner]
        safe[Safety guard]
    end
    cam --> view --> map
    cam --> camai --> track
    son --> sonai --> track
    son --> map
    son --> pos
    nav --> pos --> map
    track --> map
    map --> search --> route --> safe --> robot[Robot control]
    map --> screen[Driver's screen]
    driver([Driver]) --> safe
    map -.recording.-> splat[3D Gaussian scene, after the dive]
```

## The parts

| Part | Method | AI? | Status |
|---|---|---|---|
| View check | `quality.py`, contrast | No | Built |
| Camera person finder | YOLOX-Nano, larger if the computer allows | Yes | Trained |
| Sonar person finder | Our own network, `lab/sonar_net` | Yes | Trained, finds 25.1% in a new place. Not ready |
| Tracker | Links boxes from frame to frame | No | To build |
| Position estimate | Particle filter: motion, depth, sonar against the map | No | To build |
| Shared map | 10 cm grid, chances updated with Bayes' rule | No | To build |
| Search planner | Goes to the place that teaches it the most | No | To build |
| Route planner | A* search, always with a way back | No | To build |
| Safety guard | Fixed rules | **Never** | Part exists on the ESP32 |
| 3D scene | Gaussian splatting of a recorded dive | Yes | Last |
| Typed instructions | GR00T or pi. Suggests goals, never drives past the safety guard | Yes | Later |

## One message for every finder
All finders send this, so a new sensor or model can be added without changing the rest:

| Field | Example |
|---|---|
| time | 12.40 s |
| source | `camera` or `sonar` |
| what | `person` |
| score | 0.82 |
| direction | 12 degrees right, 5 degrees down. Sonar cannot tell up from down |
| distance | 3.1 m, or unknown. One camera cannot measure it |
| robot position | x, y, depth, heading, and how unsure |

## Who to believe

| Water | Camera | Sonar |
|---|---|---|
| Clear, above about 2 m visibility | Leads | Gives the distance |
| Murky, 0.6 to 2 m | Confirms up close | Leads |
| Muddy, below 0.6 m | Ignored | Alone. Alerts say "shape only" |

## Camera and sonar combination
Notes for the main brain. Nothing here is built yet.

### Idea: the camera teaches the sonar (CMHD, noted 2027-01-01)
CMHD is cross-modal heterogeneous distillation. A large camera model that is already trained (the
teacher) helps to train a small sonar model (the student). It comes from a summary the user shared.
We haven't read the paper itself.

1. Record camera and sonar of the same scene at the same time.
2. The teacher is frozen. It looks at the photo and says how sure it is that something is there, and
   what it is.
3. The student looks at the sonar picture. It learns from the sonar labels and from the teacher.
4. The teacher only counts where it is at least 0.5 sure of both answers.
5. The teacher never teaches the box. Camera and sonar see shapes and places differently, so boxes
   come from sonar labels only.
6. After training the teacher is thrown away. The robot runs only the student, at no extra cost.

`total = (5 box + object + kind) + (0.5 object from teacher + 0.1 kind from teacher)`

The object part from the teacher uses cross-entropy, the kind part KL divergence. Both are averaged
over the places where the teacher counts.

| Their result | mAP |
|---|---|
| YOLOX-Nano, sonar only | about 67.0% |
| YOLOX-S-Ghost, sonar only | 77.0% |
| The same, taught by a sonar model | 75.5% |
| The same, taught by a camera model | 79.6% |

So the camera teacher adds 2.6 points. The "+12" in the summary is against the smaller Nano model.

**Where it fits:** it helps to train the sonar finder. While the robot runs, the finders still never
talk to each other, and the shared map combines them ("Who to believe" and "Alerts").

**Before we can use it:**
- Paired recordings that we may train on. The German lake is never used for training (decision 45).
- A way to match a place in the photo to a place in the sonar picture. A camera gives no distance, a
  sonar no height.
- A change for our network. It has one heatmap per kind, not separate object and kind outputs.
- Clear water. In murky water the teacher is unsure and teaches nothing.
- A teacher trained without the drowning photos, if we ever want to share the student.

## Alerts
1. **Possible:** one sensor saw something over several frames.
2. **Likely:** camera and sonar agree on the place, or one sensor saw it again from another side.
3. **Confirmed:** only a human can press this.

A missing answer never lowers an alert. If the camera sees nothing in muddy water, the sonar alert
stays.

## When something fails

| Failure | What happens |
|---|---|
| Camera blind | The map stops marking places as searched by camera |
| Sonar lost | Slow down, driver steers, no automatic search |
| Position unsure | The map gets less sure too, and the robot looks for a known place |
| AI program stops | The driver keeps full control. Safety does not depend on AI |
| Cable lost | The ESP32 brings the robot up |

## Rules
- The AI finds and suggests. The driver decides.
- The map has three answers: searched, unsure, never seen. "Never seen" is never shown as "empty".
- Each AI model is scored alone first, then the whole system on recorded dives.
- Every message is saved, so any dive can be replayed through a newer model.

## Build order
1. Tracker, on camera video
2. Sonar person finder
3. The shared message, with camera and sonar replayed together from the paired diver recordings
4. Position estimate and shared map
5. Screen: camera, sonar, map and alerts
6. Search and route planner, in the simulator first
7. 3D scene, then typed instructions

## Still open
- Which imaging sonar. UATD used a Tritech Gemini 1200ik, so a similar one
  fits our training data best.
- How the robot learns its true position. Depth and heading alone drift. Underwater GPS
  or a speed sensor (DVL) would help, and both cost a lot.
- `design/` shows the robot brain in Rust. Our code is Python. Stay with Python until speed is a
  problem.
