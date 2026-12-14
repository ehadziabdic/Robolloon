# API Constants

Source: https://manual.coppeliarobotics.com/en/apiConstants.htm
Fetched: 2026-12-09

Relevant constants:

## Joint modes

- `sim.jointmode_kinematic`
- `sim.jointmode_dependent`
- `sim.jointmode_dynamic`

Robolloon uses `sim.jointmode_kinematic` for the pan and tilt joints so that `sim.setJointPosition` directly sets their position.

## Simulation states

- `sim.simulation_stopped`
- `sim.simulation_paused`
- `sim.simulation_advancing_firstafterstop`
- `sim.simulation_advancing_running`
- `sim.simulation_advancing_lastbeforepause`
- `sim.simulation_advancing_firstafterpause`
- `sim.simulation_advancing_abouttostop`
- `sim.simulation_advancing_lastbeforestop`

Robolloon checks `simulation_stopped` before starting and during cleanup.

## Special handles

- `sim.handle_world`
- `sim.handle_parent`
- `sim.handle_inverse`
- `sim.handle_all`
- `sim.handle_all_except_explicit`

Robolloon uses `sim.handle_world` for world-frame positions and matrices.

## Drawing object attributes

- `sim.drawing_painttag`: rendered by vision sensors too
- `sim.drawing_overlay`: rendered on top of scene objects

Use these if a virtual beam must be visible to a vision sensor without contaminating HSV detection; keep such marks low-saturation if spot detection is active.
