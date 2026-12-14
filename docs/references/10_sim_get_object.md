# sim.getObject

Source: https://manual.coppeliarobotics.com/en/regularApi/simGetObject.htm
Fetched: 2026-12-09

Retrieves an object handle from its path and alias.

## Synopsis

```text
int objectHandle = sim.getObject(string objectPath, dict options = {})
```

## Arguments

- `objectPath`: path and alias of the object
- `options`: optional map
  - `noError(bool)`: suppress error if object is not found
  - `index(int)`: fetch the n-th matching object, zero based
  - `proxy(int)`: search hierarchy of a proxy object

## Return values

- `objectHandle`: handle of the object, or `-1`
