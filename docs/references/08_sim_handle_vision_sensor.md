# sim.handleVisionSensor

Source: https://manual.coppeliarobotics.com/en/regularApi/simHandleVisionSensor.htm
Fetched: 2026-12-09

Handles a vision sensor: clears previous image processing data, reads an image and runs vision callbacks. With external input, only clearing is performed.

## Synopsis

```text
int detectionCount, list packet1, list packet2, etc. = sim.handleVisionSensor(int visionSensorHandle)
```

## Arguments

- `visionSensorHandle`: handle of the sensor, or `sim.handle_all` or `sim.handle_all_except_explicit`

## Return values

- `detectionCount`: number of sensors that triggered a detection
- `packet1`: 15 auxiliary values: minimum and maximum of `[intensity, red, green, blue, depth]`, then average of `[intensity, red, green, blue, depth]`
- extra packets come from image processing components

Note: `sim.getVisionSensorImg` and `sim.getVisionSensorDepth` say their data is only meaningful after this function was called. In Robolloon sensors are automatic, so `sim.step()` handles them.
