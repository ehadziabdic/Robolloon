# Robolloon

Camera-guided balloon detection, tracking and laser pointing. Simulation first,
hardware later. The simulator is CoppeliaSim, driven from Python over the ZMQ
remote API. ROS 2 is a later transport choice for the physical stage, not the
current simulation stack.

## Run the robot

1. Install CoppeliaSim Edu (already installed on this machine at
   `C:\Program Files\CoppeliaRobotics\CoppeliaSimEdu`).
2. Start CoppeliaSim and open `environment/robolloon_scene.ttt`. The ZMQ add-on must be enabled (it is by default on this machine).
3. Run from this folder while CoppeliaSim is open:

```powershell
python -m robolloon.run --seconds 10 --views external --fusion auto --log data/runs/run.csv
```

The pipeline connects to the open simulator, runs and writes a CSV per frame in
`data/runs/`. Add `--launch` only if you want Python to start CoppeliaSim for
you; the stable path is to open it yourself.

## Test the cameras

Open `notebooks/00_camera_test.ipynb` and run the cells in order. It starts with
one setup and one scene, then can run all six setups (A to F). The measuring
cells read the CSVs with pandas, print the table, apply the rule and plot.

Rule: a setup wins only if it is at least 20 percent better in RMS pointing
error or pop rate, while time to lock and frame cost get no more than 20 percent
worse. Ties go to the simpler setup. Depth measurement is reported beside it.

Change geometry, detector or timing in `environment/config.yaml`, restart the
kernel, and rerun from the top.

## Depth camera readiness

Every view has a `depth_enabled` flag and the fusion stage has a depth range
step. With a depth camera: set `depth_enabled: true` on a view and
`fusion.range_mode: depth`; the pipeline reads metres from the sensor, takes the
median depth inside the detection box, adds the balloon radius to reach the
centre, and logs `range_m`, `range_source` and `gt_range_m`. With no depth
camera the normal (RGB-only) path is unchanged: stereo, apparent radius, plane.

## Layout

```text
robolloon/          the pipeline, plain module names
├── coppelia.py     ZMQ adapter: images, depth, joints, truth, balloon motion
├── config.py       typed settings from environment/config.yaml
├── kinematics.py   transforms, FK, IK, Jacobian, projection, triangulation
├── cameras.py      three views, association, fusion, range sources
├── scene.py        synthetic renderer and balloon scenes
├── capture.py      synthetic, video, image folder and webcam sources
├── detect.py       HSV baseline + optional Ultralytics adapter
├── track.py        stability filter, tracker, scan policy
├── gimbal.py       aim, rate limit, joint limits
├── laser.py        virtual beam, spot detection, pop dwell
├── safety.py       interlock, arming timer, watchdog
├── logging.py      CSV rows and run metadata
├── evaluate.py     metrics, distance error, camera decision rule
├── run.py          end-to-end loop and CLI
environment/config.yaml       every tunable
notebooks/00_camera_test.ipynb   the camera test
environment/robolloon_scene.ttt   baked-in scene: 3 vision sensors + laser
data/runs/                    logs and results (generated)
```

## Install

```powershell
python -m pip install -r requirements.txt
```

## Predictive aim and motion shaping

A 3D constant-velocity tracker (`track.WorldTracker`) estimates the locked
balloon's world velocity from the fused point. The aim point is led by
`gimbal.lead_s` (default 33 ms, one control step): the beam is checked
against where the balloon will be after the sim step, not where it was when
the frame was read. This was the shipped default after A/B testing in
CoppeliaSim (2026-12-22): post-step truth RMS fell 32-47% (fastest
2.32 to 1.58 deg, normal 0.64 to 0.38, fast 0.79 to 0.42) with identical pop
frames. Set `lead_s: 0.0` to reproduce the old aim exactly.

An acceleration-limited motion shaper is also implemented
(`gimbal.accel_deg_s2`, velocity state, position gain, deadband, optional
jerk limit) but is off by default. At 4000 deg/s^2 it halved the commanded
acceleration peaks, yet on short handovers it arrives outside the 2 deg
arming threshold one tick later than the deadbeat step, which resets the
arming timer and costs a full dwell in pop time. Revisit it at the hardware
stage, where the tradeoff is servo current measured on a bench clamp rather
than lost dwell in simulation. Commanded joint rate, acceleration and jerk
are logged every frame (`cmd_rate_*`, `cmd_accel_*`, `cmd_jerk_*`) together
with `truth_err_deg`, so the A/B can be rerun from the CSVs alone. CLI
overrides: `--lead-s`, `--accel-deg-s2`, `--jerk-deg-s3`.

## Universal detection and Arduino-ready control

Normal RGB camera and 3D depth camera are both supported. Depth is optional:
stereo, then depth, then apparent radius, then the known plane. All code that
touches hardware goes through one small interface: camera frames in, yaw and
pitch out, laser pin, LED and buzzer out, hardware switch and link liveness in.
Sim-only CoppeliaSim truth (`ground_truth`) and spot drawing (`effects`) are
injected explicitly and never feed control; control uses the detection and the
fused 3D point. That is the seam the physical robot reuses unchanged.

### Balloons with ML

COCO-pretrained YOLO has no balloon class (closest proxy is `sports ball`), so
zero-shot YOLO is not reliable for balloons. The practical ML path is a
fine-tuned single-class YOLO26n: render 1,500 to 3,000 CoppeliaSim images with
automatic boxes from ground-truth projections, vary lighting, blur and
background, train, then export ONNX. HSV remains the baseline and a same-day
fallback. YOLOE open-vocabulary detection with the prompt "red balloon" is the
no-training alternative to test first on your footage.

### Arduino concept

The host still runs vision, tracking and the safety gate. A small serial line
protocol carries the commands: `A<yaw>,<pitch>` aim in degrees, `L0/L1` laser,
`B0/B1` buzzer, `?` heartbeat with `!` reply, `S` state request. No port is
opened until hardware. `robolloon/serial_protocol.py` formats and parses those
lines; `robolloon/serial_gimbal.py` is the device that sends them. The board
must clamp angles, check its own heartbeat watchdog, and turn the laser off on
timeout, bad input, reset, or an open hardware switch. Run it as:

```powershell
python -m robolloon.run --backend hardware --port COM5 --camera 0 --seconds 10
```

## Safety

Class 2 laser, 650 nm, at most 1 mW, fixed to the gimbal, fail-closed, hardware
switch in series. Simulation only until you decide otherwise.