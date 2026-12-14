# sim.getVisionSensorImg

Source: https://manual.coppeliarobotics.com/en/regularApi/simGetVisionSensorImg.htm
Fetched: 2026-12-09

Reads the image of a vision sensor. The data is only valid after `sim.handleVisionSensor` was called. In stepped simulation, automatic sensors are handled by `sim.step()`.

## Synopsis

```text
bytes image, list resolution = sim.getVisionSensorImg(
    int sensorHandle, int options = 0, float rgbaCutOff = 0.0,
    list pos = [0, 0], list size = [0, 0])
```

## Arguments

- `sensorHandle`: handle of the vision sensor
- `options`: bit coded
  - 1: greyscale image, one byte per pixel
  - 2: add an alpha channel, RGBA or greyscale+A
- `rgbaCutOff`: alpha is 255 below this depth, 0 above; 0.0 near plane, 1.0 far plane
- `pos`: portion position, default `[0, 0]`
- `size`: portion size, default `[0, 0]`, meaning full resolution

## Return values

- `image`: image buffer. Use `sim.unpackUInt8Table` for an integer array.
- `resolution`: `[resolutionX, resolutionY]`

In Robolloon the returned bytes are RGB and bottom-up, so the code reverses rows and converts RGB to BGR for OpenCV.
