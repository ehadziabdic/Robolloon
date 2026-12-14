# Camera Position Comparison

## What we tested

The robot must find a balloon, turn toward it, and point a laser at it.
Where should the camera sit?

- **External:** fixed camera on a tripod, behind and above the robot.
- **Mast:** fixed camera on a pole on the robot base.
- **TCP:** camera on the moving laser head, looking along the beam.

We tested six setups. Each setup ran the same robot code in CoppeliaSim
for 8 seconds, with 3 balloons. Only the cameras changed.

| ID | Views | Detect | RMS deg | Hit | Pop rate | Lock s | Cost ms | Range m |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| A | external | 1.000 | 0.256 | 1.000 | 1.000 | 0.133 | 37.0 | 0.022 |
| B | mast | 1.000 | 0.155 | 1.000 | 1.000 | 0.133 | 27.6 | 0.037 |
| C | tcp | 1.000 | 0.771 | 0.913 | 0.333 | 0.133 | 30.9 | 0.006 |
| D | external+mast | 1.000 | 0.204 | 1.000 | 1.000 | 0.133 | 48.9 | 0.001 |
| E | external+tcp | 1.000 | 0.963 | 1.000 | 0.333 | 0.133 | 47.2 | 0.083 |
| F | external+mast+tcp | 0.999 | 0.200 | 0.985 | 1.000 | 0.133 | 52.0 | 0.003 |

Source file: `data/runs/camera_position_comparisons.csv`. The notebook
rewrites this file automatically every time the measure cell runs.

## What the columns mean

- **Detect:** fraction of frames where a balloon was seen. `1.000` means
  every frame had a balloon. This alone does not mean the robot aimed well.
- **RMS deg:** average aiming error in degrees, over frames where the
  laser was armed. Lower is better. `0.155` is very accurate. `0.963` is
  much worse.
- **Hit:** fraction of armed frames where the laser spot was confirmed
  on the balloon. `1.000` means every armed frame hit.
- **Pop rate:** balloons popped divided by balloons shown. `1.000` means
  all 3 popped. `0.333` means 1 of 3 popped.
- **Lock s:** median time to lock. `0.133` seconds for every setup. The
  stabiliser needs a few frames before it trusts a detection.
- **Cost ms:** median total processing time per frame. Lower is faster.
  More cameras cost more time.
- **Range m:** distance error in metres. How wrong the estimated balloon
  distance was. Lower is better. Empty would mean the laser never armed,
  so no distance was ever measured.

## Results in plain words

**Mast alone (B) was best overall.** Smallest aiming error
(`0.155 deg`), all balloons popped, and the fastest frame time
(`27.6 ms`). It sees the workspace from above the robot, stays still,
and is close to the gimbal, so aim corrections are small.

**External alone (A) was also good.** All balloons popped, error
`0.256 deg`. It sees everything, including the laser spot, but it is far
from the robot, so distance must be guessed from balloon size.

**TCP alone (C) was weakest.** Only 1 of 3 balloons popped, error
`0.771 deg`. The camera moves with the laser, so every aim movement
moves the image. The tracker kept switching balloons until we added a
sticky lock. Even then it stayed shaky. Its one strength is distance:
`0.006 m`, the best single camera, because the camera sits at the laser.

**External + mast (D) had the best distance.** Error `0.001 m`, because
two fixed views triangulate the balloon position. All balloons popped.
Cost is higher (`48.9 ms`) because two images are processed.

**External + TCP (E) was disappointing.** Only 1 of 3 popped, worst
aiming error (`0.963 deg`) and worst distance (`0.083 m`). Mixing a still
camera with a moving camera made fusion jump between balloons. More
cameras did not help here.

**All three together (F) popped everything** with good aim
(`0.200 deg`) and good distance (`0.003 m`), but it is the slowest
(`52.0 ms` per frame). Accuracy is similar to D, cost is higher.

## Scenarios: what each setup is good for

- **Simple, cheap robot:** mast alone (B). Best aim, fast, one camera.
- **Need best distance:** external + mast (D). Two still views give true
  3D position by crossing rays. This is the best choice if the professor
  requires distance calculation.
- **Need to see the laser spot:** external (A or D). A still camera sees
  both balloon and spot at the same time, so hits are easy to confirm.
- **Tool camera ideas:** TCP (C) is fine for fine aiming once locked, and
  its distance is excellent. But alone it must scan to find balloons and
  its image moves while aiming. Use it with a fixed camera, not alone.
- **Avoid:** external + TCP (E) as tested. The moving view destabilised
  fusion and gave the worst aim and distance.

## Fairness note

All setups used the same detector, tracker, safety rules and scenes.
Only cameras changed. TCP used a sticky lock (same balloon until pop or
15 missed frames). Identity came only from detections, never from
simulator truth. Fixed cameras did not use the lock, so A and B are
unchanged baselines. The comparison is fair: differences come from
camera placement, not from different code paths hiding failures.

## Recommendation

For the physical robot, use **mast** if only one camera is allowed.
Use **external + mast** if distance accuracy matters most and frame
budget allows two cameras. Add TCP only as an extra fine-aim sensor,
never as the only camera.
