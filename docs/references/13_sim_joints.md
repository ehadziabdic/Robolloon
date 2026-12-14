# Joint API Functions

Sources:
- https://manual.coppeliarobotics.com/en/regularApi/simSetJointPosition.htm
- https://manual.coppeliarobotics.com/en/regularApi/simGetJointPosition.htm
- https://manual.coppeliarobotics.com/en/regularApi/simSetJointMode.htm
- https://manual.coppeliarobotics.com/en/regularApi/simGetJointMode.htm
- https://manual.coppeliarobotics.com/en/regularApi/simGetJointInterval.htm
Fetched: 2026-12-09

## sim.setJointPosition

Sets the linear or angular position of a joint. Cannot be used with spherical joints.

```text
sim.setJointPosition(int objectHandle, float position)
```

## sim.getJointPosition

```text
float position = sim.getJointPosition(int objectHandle)
```

## sim.setJointMode

```text
sim.setJointMode(int jointHandle, int jointMode)
```

Joint modes: `sim.jointmode_kinematic`, `sim.jointmode_dependent`, `sim.jointmode_dynamic`.

## sim.getJointMode

```text
int jointMode = sim.getJointMode(int jointHandle)
```

## sim.getJointInterval

```text
bool cyclic, list interval = sim.getJointInterval(int objectHandle)
```

`interval[0]` is the minimum allowed value, `interval[1]` is the range. Maximum is their sum. For cyclic joints the interval has no meaning.

Robolloon sets pan and tilt joints to kinematic mode and commands them with `sim.setJointPosition` in radians.
