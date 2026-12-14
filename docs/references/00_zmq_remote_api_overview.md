# ZMQ Remote API Overview

Source: https://manual.coppeliarobotics.com/en/zmqRemoteApiOverview.htm
Fetched: 2026-12-09

The ZeroMQ remote API controls CoppeliaSim from an external application. It exposes all regular `sim.*` API functions, plus enabled plugin APIs. It works through ZeroMQ and the `simZMQ` plugin plus add-on. It supports stepped simulation, synchronized with each simulation step, and remote control of the simulator.

Python client installation:

```sh
python3 -m pip install coppeliasim-zmqremoteapi-client
```

Basic stepping example:

```python
from coppeliasim_zmqremoteapi_client import RemoteAPIClient

client = RemoteAPIClient()
sim = client.require('sim')
sim.setStepping(True)
sim.startSimulation()

while (t := sim.getSimulationTime()) < 3:
    print(f'Simulation time: {t:.2f} [s]')
    sim.step()

sim.stopSimulation()
```

The client defaults to `host='localhost'`, `port=23000`.

Related: https://github.com/CoppeliaRobotics/zmqRemoteApi
