# ZMQ Remote API Python Client README

Source: https://raw.githubusercontent.com/CoppeliaRobotics/zmqRemoteApi/master/clients/python/README.md
Fetched: 2026-12-09

Python client for the ZMQ Remote API, protocol version 2. Package version 2.x matches the protocol version used by CoppeliaSim.

Install:

```sh
python3 -m pip install coppeliasim-zmqremoteapi-client
```

Usage:

```python
from coppeliasim_zmqremoteapi_client import *

client = RemoteAPIClient()
sim = client.require('sim')
h = sim.getObject('/Floor')
print(h)
```

Asyncio version:

```python
from coppeliasim_zmqremoteapi_client.asyncio import *

async def main():
    async with RemoteAPIClient() as client:
        sim = await client.require('sim')
        h = await sim.getObject('/Floor')
        print(h)

asyncio.run(main())
```

On Windows, if asyncio does not work, set:

```python
asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
```

For many sequential requests, use `asyncio.gather` for throughput.
