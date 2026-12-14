# sim.getVisionSensorDepth

Source: https://manual.coppeliarobotics.com/en/regularApi/simGetVisionSensorDepth.htm
Fetched: 2026-12-09

Reads the depth buffer of a vision sensor. Valid only after `sim.handleVisionSensor` was called. In stepped simulation, automatic sensors are handled by `sim.step()`.

## Synopsis

```text
bytes depth, list resolution = sim.getVisionSensorDepth(
    int sensorHandle, int options = 0,
    list pos = [0, 0], list size = [0, 0])
```

## Arguments

- `sensorHandle`: handle of the vision sensor
- `options`: bit coded
  - 1: return distances in metres; otherwise values in `[0, 1]`, where 0 is the near clipping plane and 1 the far clipping plane
- `pos`: portion position, default `[0, 0]`
- `size`: portion size, default `[0, 0]`, meaning full resolution

## Return values

- `depth`: float32 buffer. Use `sim.unpackFloatTable` to obtain an array.
- `resolution`: `[resolutionX, resolutionY]`

Robolloon calls this with `options=1`, so the values are metres.
