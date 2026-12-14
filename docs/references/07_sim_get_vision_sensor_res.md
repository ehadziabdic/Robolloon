# sim.getVisionSensorRes

Source: https://manual.coppeliarobotics.com/en/regularApi/simGetVisionSensorRes.htm
Fetched: 2026-12-09

Returns the resolution of a vision sensor.

## Synopsis

```text
list resolution = sim.getVisionSensorRes(int sensorHandle)
int[2] resolution = sim.getVisionSensorRes(int sensorHandle)
```

## Arguments

- `sensorHandle`: handle of the vision sensor

## Return values

- `resolution`: array containing x and y resolution, `[width, height]`
