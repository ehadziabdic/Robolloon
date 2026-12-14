# Accessing Scene Objects

Source: https://manual.coppeliarobotics.com/en/accessingSceneObjects.htm
Fetched: 2026-12-09

Objects are referenced by handles, obtained with `sim.getObject`, which takes an object path.

From unassociated code, such as a remote API client, use absolute paths:

```python
objectHandle = sim.getObject("/Path/to/Object")
objectHandle = sim.getObject("/Object")       # if alias is unique
robotHandle = sim.getObject("/Robot[0]")      # first object with alias Robot at a level
robotHandle = sim.getObject("/Robot{4}")      # fifth object with alias Robot in the scene
```

Optional search options are a map:

```python
sim.getObject("/Robot", {"index": i, "noError": True})
```

Robolloon uses absolute paths such as `/base/pan`, `/base/pan/holder/tilt`, `/balloon1`.
