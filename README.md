# Robolloon

A robot that finds a balloon with a camera, tracks it, and points a low-power
laser at it with a 2-DOF pan-tilt gimbal. Simulation first, hardware later.

## Run the robot

1. Install Webots R2025a: https://github.com/cyberbotics/webots/releases
2. Open `worlds/robolloon.wbt`.
3. Press play.

The controller `robolloon_controller` runs detection, tracking, aiming, the
virtual laser and the CSV log (`data/runs/`).

Without Webots, the same loop runs on synthetic frames:

```powershell
python -m robolloon.run --seconds 10 --views external,mast,tcp --fusion auto
```

## Test the cameras

Open `notebooks/camera_test.ipynb` and run the cells in order:

1. It generates one world per scene.
2. It runs Webots for each camera setup (A to F). You can run one setup and watch it, or run them all.
3. It reads the CSVs with pandas and prints the metrics table.
4. It applies the rule and plots accuracy, pop rate and frame cost.

The rule, fixed before results: a setup wins only if it is at least 20 percent better in RMS pointing error or pop rate, and time to lock and frame cost get no more than 20 percent worse. Ties go to the simpler setup. Speed is a guardrail, not the score.

Change any tunable in `configs/default.yaml`, restart the kernel, rerun from step 1.

## Layout

```text
robolloon/            the pipeline, plain module names
├── config.py         typed settings from configs/default.yaml
├── kinematics.py     transforms, FK, IK, Jacobian, projection, triangulation
├── devices.py        backend-neutral interfaces and the simulated gimbal
├── cameras.py        three views, association, fusion
├── scene.py          deterministic balloons, renderer, ground truth
├── capture.py        synthetic, video, image folder, webcam sources
├── detect.py         HSV baseline + optional Ultralytics adapter
├── track.py          stability filter, tracker, scan policy
├── gimbal.py         aim, rate limit, joint limits
├── laser.py          virtual beam, spot detection, pop dwell
├── safety.py         interlock, arming timer, watchdog
├── logging.py        CSV rows and run metadata
├── evaluate.py       metrics and the camera decision rule
├── webots.py         Webots device adapters
├── export_models.py  generates worlds/robolloon.wbt
└── run.py            the end-to-end loop
controllers/robolloon_controller/   Webots entry point (name fixed by Webots)
notebooks/camera_test.ipynb         the camera test
configs/default.yaml               every tunable
worlds/                             generated Webots worlds
data/runs/                          logs and results (generated)
archive/coppelia-sim/               colleague's original demo, untouched
```

## Detectors

HSV is the default. A COCO-pretrained YOLO has no balloon class, so YOLO is only
worth adding if HSV misses the targets. `robolloon/detect.py` already accepts an
Ultralytics model when you get there.

## Safety

Class 2 laser, 650 nm, at most 1 mW, fixed to the gimbal, fail-closed, hardware
switch in series. Simulation only until you decide otherwise.

## Status

Code written and set up. Nothing was run for you: no test suite, no results. The
Webots world is generated but not executed here (Webots is not installed on this
machine).