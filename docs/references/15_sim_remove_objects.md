# sim.removeObjects

Source: https://manual.coppeliarobotics.com/en/regularApi/simRemoveObjects.htm
Fetched: 2026-12-09

Removes one or several objects from the scene.

## Synopsis

```text
sim.removeObjects(int[] objectHandles, bool delayedRemoval = false)
```

## Arguments

- `objectHandles`: handles of objects to remove
- `delayedRemoval`: whether removal should be delayed, for example when a script destroys itself. Default false.

Robolloon removes the temporary vision sensors it creates during cleanup.
