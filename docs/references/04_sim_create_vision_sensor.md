# sim.createVisionSensor

Source: https://manual.coppeliarobotics.com/en/regularApi/simCreateVisionSensor.htm
Fetched: 2026-12-09

Creates a vision sensor.

## Synopsis

```text
int sensorHandle = sim.createVisionSensor(int options, list intParams, list floatParams)
int sensorHandle = sim.createVisionSensor(int options, int[4] intParams, float[11] floatParams)
```

## Options, bit coded

- 1: explicitly handled
- 2: perspective operation mode
- 4: view frustum not shown
- 8: reserved, set 0
- 16: passive, uses external image
- 32: local lights
- 64: no fog
- 128: specific background colour for null pixels

## intParams, 4 values, Python index starts at 0

- 0: resolution x
- 1: resolution y
- 2: reserved, 0
- 3: reserved, 0

## floatParams, 11 values, Python index starts at 0

- 0: near clipping plane
- 1: far clipping plane
- 2: view angle or ortho view size
- 3: sensor size x
- 4 to 5: reserved, 0.0
- 6 to 8: null pixel red, green, blue
- 9 to 10: reserved, 0.0

Return value: `sensorHandle`, the handle of the created sensor.
