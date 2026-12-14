# Vision Sensors

Source: https://manual.coppeliarobotics.com/en/visionSensors.htm
Fetched: 2026-12-09

Vision sensors render objects in their field of view and can trigger detections when thresholds are crossed. Use them when colour, light or structure matters, for example cameras.

Differences from camera objects:

- A vision sensor has a fixed resolution. A camera has no specific resolution.
- A vision sensor image can be accessed through the API. A camera image cannot.
- Vision sensors generally use more CPU time and are slower than cameras.
- Vision sensors mainly display shapes; cameras can display all object types.

Vision sensors are added to a scene with `Add > Vision sensor`. In Robolloon they are created at runtime with `sim.createVisionSensor`.
