# ZMQ Remote API Protocol

Source: https://raw.githubusercontent.com/CoppeliaRobotics/zmqRemoteApi/master/PROTOCOL.md
Fetched: 2026-12-09

Connect a REQ socket to `tcp://*:23000` by default. Messages are encoded and decoded with CBOR.

Request fields:

- `func`: function name to call, or `_executed_`
- `args`: arguments, or callback return values
- `uuid`: client unique identifier
- `ver`: protocol version, currently 2
- `lang`: client language, optional
- `timeout`: timeout in seconds, optional
- `argsL`: argument count hint

Example request:

```json
{
  "func": "sim.getObject",
  "args": ["/Floor"],
  "uuid": "c06b3832-5008-4cbb-b372-46ff92cacfe5",
  "ver": 2,
  "lang": "python",
  "timeout": 60,
  "argsL": 1
}
```

Response fields:

- `err`: error message when a call failed
- `func`: possible wait or callback function name
- `ret`: return values

Example response:

```json
{"ret": [37]}
```

Error example:

```json
{"err": "Object does not exist. (in function 'sim.getObject')"}
```

Protocol version 2 applies to CoppeliaSim 4.6.0 or later. Version 1 applies to 4.5.1 and earlier.
