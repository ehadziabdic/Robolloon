# sim.getObjectPosition and sim.setObjectPosition

Sources:
- https://manual.coppeliarobotics.com/en/regularApi/simGetObjectPosition.htm
- https://manual.coppeliarobotics.com/en/regularApi/simSetObjectPosition.htm
Fetched: 2026-12-09

## sim.getObjectPosition

```text
list position = sim.getObjectPosition(int objectHandle, int relativeToObjectHandle = sim.handle_world)
```

Returns `[x, y, z]`. Use `sim.handle_world` for absolute position.

## sim.setObjectPosition

Sets the x, y and z coordinates of an object. Dynamically simulated objects and their hierarchy are dynamically reset; static shapes are not.

```text
sim.setObjectPosition(int objectHandle, list position, int relativeToObjectHandle = sim.handle_world)
```

Robolloon uses this every frame to move balloons along seeded sine paths, and uses a position far below the floor to hide a popped balloon.
