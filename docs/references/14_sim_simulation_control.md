# Simulation Control API

Sources:
- https://manual.coppeliarobotics.com/en/regularApi/simSetStepping.htm
- https://manual.coppeliarobotics.com/en/regularApi/simStartSimulation.htm
- https://manual.coppeliarobotics.com/en/regularApi/simStep.htm
- https://manual.coppeliarobotics.com/en/regularApi/simStopSimulation.htm
- https://manual.coppeliarobotics.com/en/regularApi/simGetSimulationState.htm
Fetched: 2026-12-09

## sim.setStepping

```text
int prevStepLevel = sim.setStepping(bool enable)
```

Enables or disables stepping mode. When enabled, each simulation step must be triggered explicitly with `sim.step()`. Stepping is cumulative, so it must be disabled the same number of times it was enabled.

## sim.startSimulation

```text
sim.startSimulation()
```

Requests start or resume.

## sim.step

```text
sim.step()
```

Triggers the next simulation step when in stepping mode. When the simulation is running, it returns only after simulation time changes.

## sim.stopSimulation

```text
sim.stopSimulation(bool wait = false)
```

Requests a stop. With `wait=False` it only triggers a stop request. With `wait=True` it waits for the stopped state; the calling script must not be the main or simulation script and should run threaded.

## sim.getSimulationState

```text
int simulationState = sim.getSimulationState()
```

States include `sim.simulation_stopped` and `sim.simulation_advancing_running`.
