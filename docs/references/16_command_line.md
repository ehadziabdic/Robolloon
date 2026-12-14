# CoppeliaSim Command Line

Source: https://manual.coppeliarobotics.com/en/commandLine.htm
Fetched: 2026-12-09

Relevant options:

- `-v<verbosity>`: console verbosity, default `loadinfos`
- `-w<verbosity>`: status bar verbosity
- `-c<scriptString>`: execute a script string after sandbox initialization
- `-H`: true headless mode. No GUI dependencies, but a display server is required. Vision sensors do not work unless they use Pov-Ray rendering mode.
- `-h`: emulated headless mode. Suppresses GUI elements but otherwise runs normally. Vision sensors work.
- `-s<milliseconds>`: automatically start and run the simulation for a time. `0` disables automatic stopping.
- `-q`: quit after the first simulation run ends
- `-f<scene.ttt>`: load a scene
- `-G<key>=<value>`: named parameter

Example from the manual:

```sh
coppeliaSim.exe -h -s5000 -q myScene.ttt
```

Robolloon launches with `-h` so vision sensors still render.
