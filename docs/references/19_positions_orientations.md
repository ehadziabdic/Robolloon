# Positions, Orientations and Matrices

Source: https://manual.coppeliarobotics.com/en/positionOrientationTransformation.htm
Fetched: 2026-12-09

CoppeliaSim uses metres and radians.

## Rotation matrices

A rotation matrix is expressed as a 9-element table in row-major order:

```text
(Xx, Yx, Zx, Xy, Yy, Zy, Xz, Yz, Zz)
```

where each triplet is a reference frame axis expressed in the parent frame.

## Transformation matrices

A transformation matrix is expressed as a 12-element table in row-major order, with the last row omitted:

```text
(Xx, Yx, Zx, X, Xy, Yy, Zy, Y, Xz, Yz, Zz, Z)
```

This is the layout used by `sim.setObjectMatrix` and `sim.getObjectMatrix`.

## Poses

A pose is a 7-element table:

```text
(X, Y, Z, Qx, Qy, Qz, Qw)
```

Useful conversion functions:

- `sim.buildPose`
- `sim.poseToMatrix`
- `sim.matrixToPose`
- `sim.buildMatrix`
- `sim.getEulerAnglesfromMatrix`

Robolloon builds a 3x4 numpy matrix as `np.column_stack((rotation_columns, position))`, then flattens it row-major to 12 values.
