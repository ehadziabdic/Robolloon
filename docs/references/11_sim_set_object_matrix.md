# sim.setObjectMatrix and sim.getObjectMatrix

Sources:
- https://manual.coppeliarobotics.com/en/regularApi/simSetObjectMatrix.htm
- https://manual.coppeliarobotics.com/en/regularApi/simGetObjectMatrix.htm
Fetched: 2026-12-09

## sim.setObjectMatrix

Sets the transformation matrix of an object. Dynamically simulated objects and their hierarchy are dynamically reset; static shapes are not.

```text
sim.setObjectMatrix(int objectHandle, list matrix, int relativeToObjectHandle = sim.handle_world)
```

Matrix layout: 12 values `[Vx0 Vy0 Vz0 P0 Vx1 Vy1 Vz1 P1 Vx2 Vy2 Vz2 P2]`, row-major, last row omitted.

`relativeToObjectHandle` can be `sim.handle_world`, `sim.handle_inverse`, `sim.handle_parent`, or an object handle.

Robolloon sends OpenCV camera poses converted to CoppeliaSim sensor axes:

```python
mat = np.column_stack((pose[:3, :3] @ np.diag([-1.0, -1.0, 1.0]), pose[:3, 3]))
sim.setObjectMatrix(sensor, mat.ravel().tolist(), sim.handle_world)
```
