# Software checklist

Goal: v1 sweeps a pool, notices a shape, checks it with the camera and alerts the driver.

## Team

### Now
- [ ] Read the sonar label: L081MTW fits our board, L081M4W needs an RS485 adapter
- [ ] Ask Robu: do the ESCs reverse without programming, and is 1500 µs stop?
- [ ] Get a dummy, two decoys and a printed marker
- [ ] Book the pool and a second person for safety
- [ ] Take 500 to 1,000 photos with the vehicle's own camera, some with no dummy
- [ ] Take a separate test set on another day

### Before the hull is closed
- [ ] Test the control board in the order given on the build sheet
- [ ] Bucket test with one thruster: measure push and current at 30, 50 and 70% power.
      Stop if the current gets near 10 A
- [ ] Check that each motor turns the right way
- [ ] Pull the magnet: every motor must stop
- [ ] Wet the leak probe: the alarm must show
- [ ] Trim the vehicle so it floats about 77 g light

## Software

### Step 1: control
- [x] ESP32 control and safety logic, in the simulator
- [x] Depth hold while diving and driving, in the simulator
- [ ] ESP32 program for the real pins, sensors and motors
- [ ] First run on the real board, propellers off

### Step 2: driving
- [ ] Rust program on the Pi, with the ESP32 link
- [ ] Laptop screen: driving, video, alarms
- [ ] Record and replay every dive
- [ ] Unplug the laptop cable: it must hold, then swim up

### Step 3: search
- [ ] Bump detector from sonar
- [ ] Position estimate and map
- [ ] Probability map
- [ ] Search lanes, detour to a find, return to the lane

### Step 4: recognising a person
- [ ] Marker detection as the backup
- [ ] Label the photos and train YOLO11n
- [ ] Measure accuracy on the separate test set, and speed on the Pi
- [ ] Confirm and reject buttons that save photos for retraining

### Step 5: pool
- [ ] Shallow test on a rope: hold depth, drive, surface
- [ ] Break it on purpose: cable, magnet, low battery
- [ ] Correct the simulator from the recordings
- [ ] Full search with dummy and decoy, five times in a row
- [ ] Record a backup video of a good run
