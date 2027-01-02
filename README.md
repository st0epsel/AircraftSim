# AircraftSim

A flight simulator for fixed-wing aircraft and multirotors, built to train controllers: classical control now, RL and gradient-based (BPTT) training later. The flight-dynamics core is written in JAX and is differentiable end to end. One pure `step(vehicle, env, state, command, key, dt)` gives you `jit`, `vmap` (thousands of parallel envs) and `grad` through whole rollouts. It runs on CPU, and on an NVIDIA GPU via the optional CUDA extra. A browser viewer shows a live flying feed, a 3D trajectory cube and a 2D top view. You fly with an RC transmitter over USB (tested setup: Radiomaster Pocket, EdgeTX).

Background and design choices: [research/flight-simulation-research.md](research/flight-simulation-research.md).
How the code is organised (layers, data flow, conventions, protocol): [docs/software-outline.md](docs/software-outline.md).
What the models compute and why (dynamics, aerodynamics and ground effect, turbulence, contact and crashes, integration, rotors): [docs/concepts/](docs/concepts/README.md).

## Status

| Vehicle | Model | Notes |
|---|---|---|
| `aerosonde` | Aerosonde UAV, linear derivatives + sigmoid post-stall blend (Beard & McLain) | Electric prop; manual and stabilized modes; air or runway spawn |
| `quad_x250` | 250-class quad-X, rotor drag, motor lag, rotor inertia | Acro (rates) and Angle (self-level), selected by the mode switch; air or ground spawn |
| `quad_x250_acro`, `quad_x250_angle` | The same quad, locked to Acro or Angle | The transmitter's mode switch is ignored |
| `flying_wing` | 1.24 m, 0.85 kg flying wing (SD7037, 24° sweep, 6° dihedral); two reflex-rigged elevons, winglets, rear-mounted pusher, belly skids | Lift, drag and moment fitted to the design's CFD, damping and lateral derivatives from AeroSandbox (VLM + NeuralFoil, `tools/gen_flying_wing_aero.py`); air, hand-launch or ground spawn |
| `ultra_stick` | Ultra Stick 25e, sport aerobatic aeroplane, 1.27 m, 1.96 kg | Aerodynamics, weight and propeller published by the University of Minnesota ([sources](src/aircraftsim/aircraft/shipped/ultra_stick/SOURCES.md)); stall shape, battery and electrical data are our own |
| `racing_wing` | Zagi-like racing wing, 1.30 m, 1.55 kg, elevons, pusher | Computed with the quick estimate of the aircraft editor ([sources](src/aircraftsim/aircraft/shipped/racing_wing/SOURCES.md)) |
| `pylon_racer` | Quickie-500-size racer, 1.30 m, 1.75 kg, electric | Dimensions from the class rules, aerodynamics from the quick estimate ([sources](src/aircraftsim/aircraft/shipped/pylon_racer/SOURCES.md)) |
| `c172p` | Cessna 172P with JSBSim's data (aero tables, mass, gear, prop) | The version in Python agrees with JSBSim: aero forces within 1e-4 q̄S, trim within 0.03°, short-period / roll responses within a few %. The one that flies has its tables and a simpler engine ([sources](src/aircraftsim/aircraft/shipped/c172p/SOURCES.md)) |
| `winged_quad` | Wing with four lifting motors and a pusher, 1.5 m | Hovers, changes to wing flight and back; own design ([sources](src/aircraftsim/aircraft/shipped/winged_quad/SOURCES.md)) |
| `tiltrotor` | Two tilting motors and one at the tail, 1.5 m | The same with turning motors ([sources](src/aircraftsim/aircraft/shipped/tiltrotor/SOURCES.md)) |

**Your own aircraft** come from the built-in editor: import a CAD model as STL, enter weights, add motors, propellers, battery and control surfaces, and fly it ([section below](#your-own-aircraft)). Aircraft that hover get a flight controller you can design yourself. All aircraft are in one list and work the same way: each can be opened in the editor, changed and copied, also those that come with the program. *Reset* brings the original of those back.

All vehicles report touchdowns and show a **CRASH** banner on a hard landing, a structure strike or when they touch an obstacle. The flight ends 3 s after a crash or the finish of a race; after a crash a spectator's camera shows the aircraft, without instruments; R starts again (see [ground contact and crashes](docs/concepts/ground-contact-and-crashes.md)). Fixed-wing ground effect is modelled for all three aircraft.

There are eight **worlds** ([worlds and obstacles](docs/concepts/worlds.md)): a flat field with a small building and a flagpole for scale, the same field with a loop of gates, a canyon, a rocky coast, an alpine valley, a city, a warehouse for small quads and a wide air race for the Cessna. All but the first have a **race course** ([races, ghosts and lines](docs/concepts/races.md)): start in the start gate, follow the violet line through all gates in order without touching anything, and finish against the clock. Your best runs are saved, and you can race them as a half-transparent **ghost**. A **shadow dot** below the aircraft helps judge height on approach.

Planned next: the training groundwork (sensors and delays, domain-randomization distributions, TBPTT rollouts, Gymnasium adapter).

## Install

Requires Linux or WSL2 (Ubuntu), Python 3.12 and [uv](https://docs.astral.sh/uv/). Native Windows should also work, but it isn't tested.

```bash
uv sync                    # CPU (laptop, Xeon server)
uv sync --extra cuda       # + CUDA 12 JAX (Tower PC, RTX GPU under WSL2)
uv sync --extra editor     # + AeroSandbox: aerodynamics of your own aeroplanes in the editor
uv sync --extra tools      # + AeroSandbox and matplotlib: aero generation, documentation figures
```

## Fly

```bash
uv run aircraftsim fly                         # Aerosonde, in the air
uv run aircraftsim fly --vehicle quad_x250 --spawn ground
uv run aircraftsim fly --vehicle flying_wing --spawn launch   # hand launch at 11 m/s
uv run aircraftsim fly --world canyon --vehicle flying_wing   # race: flat, gates, canyon, coast, alpine, city, hall, airrace
uv run aircraftsim list                        # all vehicles
uv run aircraftsim tunnel my_wing              # wind tunnel for an aircraft of your own
```

Open **http://localhost:8000** in Chrome or Edge on Windows. WSL2 forwards localhost, so the browser on Windows talks to the simulator in WSL. The browser reads the transmitter and streams the sticks back to the sim, so no USB passthrough into WSL is needed.

The **start screen** has four cards: *Aircraft* and *Map* to choose what and where to fly, *Fly*, and *Analyze* to look at recorded flights. Choosing only selects: aircraft and landscape are loaded in the background, and a click on *Fly* shows a loading screen for as long as something is still missing. Then the aircraft waits at its start. **Enter** starts the 3 s countdown, and so does raising the throttle above 50 % and dropping it back to zero. **Esc** pauses; the same two ways continue the flight, again with the countdown, and fly again after a crash or the finish. The options on the command line only set what is selected at first.

**Settings** (start screen or toolbar) has three telemetry displays, *Classic* (artificial horizon, compass, rolling numbers), *FPV* (green head-up display of a fighter) and *FPV light* (soft scales, radar with the course, throttle gauge), and the camera: follow, ground pilot with automatic zoom, cockpit or orbit. The FPV displays are available with the cameras that fly along (follow and cockpit).

**Ghost and lines** (start screen) chooses the ghost to race and the trajectories to draw as lines; **Include ghost** in the top bar switches the ghost on and off. In a race, Ctrl + R (or the transmitter's reset switch) puts you back at the start. Quads start on the floor behind the start gate, other aircraft flying in it; *Map* has the other start positions.

**Analyze** shows recorded flights of one map in the 3D cube and the top view, side by side or one at a time. Choose the map and one or more aircraft at the top of the panel; the list below is grouped by aircraft and shows when, how long and how each flight ended, with the reason of a crash. A red cross marks where it happened. The map stands half transparent in the 3D cube; a slider makes it more or less opaque. All aircraft are drawn equally large, whatever their real size, so that a small one can be seen on a large map; **Aircraft size** sets how large, in % of the map. **Select finished** picks the races flown from start to finish. The slider moves all of them through time.

The sim freezes ("HOLD") until a browser is connected and sending controls. If controls stop for more than 0.25 s, the failsafe engages: neutral sticks, stabilized/angle mode, throttle cut. After 1 s without controls the sim freezes again. Every flight is recorded to `logs/` up to 3 s after a crash or the finish and appears on the Analyze page. On a course the recording starts at the start gate. The files are small (about 4 kB per second); maps and aircraft are stored once per version in `logs/maps/` and `logs/aircraft/`, so pass these two folders on together with a flight.

A block diagram with a *Display* block shows its values on a board at the left in flight, with curves that are recorded, too ([guide](docs/writing-controllers.md#105-watching-and-recording-values)).

**Stopping it:** press **Quit** on the start screen, twice. It finishes recordings and ends the program on the computer it runs on; if a wind tunnel run is going, it asks again. Ctrl + C in the terminal does the same.

**Headless server:** run `aircraftsim fly` on the server and tunnel the port with `ssh -L 8000:localhost:8000 <server>`. Alternatively, write logs there and view them later with `uv run aircraftsim view logs/`.

### Your own maps

Every map is a JSON file. *Map* → **Edit**, **Copy** or **New map** shows it on a page of its own. There you place the gates with the mouse; the rest you change in the file with VS Code: with every save the picture follows, errors are shown with their line, and you can always go back to the last valid version. Walls along the course, forests and city blocks take one line each. A map can also lie on a square of real Switzerland: **New map** → **Switzerland** shows a preview of any place, you put gates into it, and **Build** makes the landscape in the background. That needs swissloader in the folder next to this one; flying doesn't. The guide: **[Making maps](docs/making-maps.md)**.

### Your own controllers

Every aircraft has a list of **control setups** ([concept](docs/concepts/control-setups.md)): *direct* (sticks to surfaces and motors by a table), *stabilised* (the built-in controller with your values) or *code*, a controller you wrote in **Python, C++ or JAX**. Each of them is a **block diagram** that you can open and change on a canvas, and you can draw your own: sensors (exact or noisy), filters, PID, your own functions and files as blocks ([concept](docs/concepts/block-diagrams.md), [guide](docs/writing-controllers.md#10-drawing-a-controller)). You edit them in the step *Controls* of the editor; the button **Controls** below each aircraft leads there. In flight the bar at the top changes between them, and **Constants** opens the values of the active one. A transmitter switch, or `N`, changes them too; `V` changes between hover and wing flight.

All kinds of code use the same channels; JAX controllers can be trained with gradients through the simulation. Your files are in `controllers/`, and one file can fly many aircraft, each with its own values. A key (`O`) or a transmitter switch gives you the controls back at any time.

The C++ file runs unchanged inside ArduPilot, on the PC and on a flight controller:

```bash
uv run aircraftsim sitl --vehicle quad_x250    # ArduPilot's real firmware flies the simulated quad
```

From the first ten lines to the aircraft: **[Writing controllers](docs/writing-controllers.md)**.

## Your own aircraft

**Aircraft → + New aircraft** opens the editor. It saves by itself and has undo.

1. **Model.** Drop one or more STL files. The editor suggests unit and direction; check the size it shows. Control surfaces work best as separate bodies. In SolidWorks, save the assembly with one file per component, and the file names become the names of the parts. A quad doesn't need a model.
2. **Airframe.** Name each body and say what it is. Give its weight, its material, or both: without a weight, the material and the shape decide. Centre of gravity and inertia follow.
3. **Components.** Battery, ESC, motors with propellers (or a simple thrust unit for a first try), servos, receiver, lights, ballast, FPV camera and following camera. Drag them into place; **Rotate** above the picture turns them. A small picture shows what the chosen camera sees, and the views *Cockpit* and *Follow* use them in flight. Propellers have measured data: four are included, others are downloaded one by one from the [UIUC database](https://m-selig.ae.illinois.edu/props/propDB.html) when you choose them.
4. **Control surfaces.** Hinge line, travel, what they do, and where they stand with the sticks centred. For a model in one piece, draw them on the wing.
5. **Aerodynamics.** The quick estimate takes seconds.
6. **Wind tunnel** (optional). Build the mesh and look at it, choose the points in a table (angles, sideslip, deflections, speeds), then start. It takes hours and runs beside everything else.
7. **Controls.** The control setups of this aircraft: who turns the sticks into movements, with which values and channels, with a live picture. The button *Controls* on the aircraft page leads straight here.
8. **Check and fly.** What is missing, and a last try of the sticks.

An aircraft with a wing glides, one whose motors can carry it hovers, and it can do both. Motors on a **tilt mount** turn between the two.

**Hover controllers** (button on the aircraft page) shows the step responses, margins and motor output of a controller on any hovering aircraft, and suggests values that fit its motors.

Aircraft with a battery show its charge in every display and get weaker as it empties. **Settings → Battery** has an endless one.

Everything is kept in the folder `hangar/`, which git ignores, so your models stay on your computer. If you change an aircraft that comes with the program, your version of it is kept there too, and *Reset* removes it. Copy a folder to another computer to take the aircraft with you.

### Wind tunnel

The wind tunnel uses [OpenFOAM](https://openfoam.org) 14, which runs on Linux and WSL2:

```bash
sudo sh -c "wget -O - https://dl.openfoam.org/gpg.key > /etc/apt/trusted.gpg.d/openfoam.asc"
sudo add-apt-repository http://dl.openfoam.org/ubuntu
sudo apt update && sudo apt -y install openfoam14
```

Nothing has to be added to `~/.bashrc`; AircraftSim finds it in `/opt`. Start it in the editor under *Wind tunnel*, or with `aircraftsim tunnel <name>`, for example on a bigger machine: copy `hangar/<name>/` there and back. A sweep can be stopped at any time and continues where it was. It computes several points at once if cores and memory allow it (`--parallel N` to choose).

The map of points shows what is done and what is running. Click a point to see its flow: pressure on the skin, speed on cuts, streamlines. The arrows step through the angles. While a point is computed, the picture follows it live. **Test of your own** computes the flow at any angle of attack, sideslip and deflection; by command: `aircraftsim tunnel <name> --alpha 6 --beta 5 --deflect s1=10 s2=-10`. **Mesh: look at it and change it** sets a memory limit, the global mesh, the steps down to the surface, and finer cells for faces towards and away from the wind. *Show what gets refined* marks the chosen faces, *Build the mesh* shows the real cells, cut along movable planes through the centre of gravity. **Look inside** shows OpenFOAM's own settings files and logs. What it computes and how far to trust it: [docs/concepts/wind-tunnel.md](docs/concepts/wind-tunnel.md).

### Radiomaster Pocket (EdgeTX) setup

1. Plug in USB and choose **USB Joystick (HID)** on the radio. In the model's USB Joystick settings, **Classic** mode is enough (replug after changing it).
2. The four sticks are expected in AETR order: CH1 roll, CH2 pitch, CH3 throttle, CH4 yaw. Everything else (flight mode, arm, flaps, brake, and shortcuts for start, pause, reset and camera) is unused until you assign it. **Controls → Controller** shows the live channels; click **Detect** next to a function and move the stick or switch, or pick the channel by hand. Dead zone and expo are set there, too. An aircraft of your own can have other channels: **Aircraft → Controls**. Settings are saved in the browser.
3. Click **Calibrate** once and follow the two steps. This also corrects EdgeTX's slightly asymmetric centre.

### Keyboard

**Controls → Keyboard** shows all keys and changes them: click a key, then press the new one, alone or together with Ctrl, Shift, Alt or Meta (such as Ctrl + K). The defaults:

| Keys | Function |
|---|---|
| W S A D | left stick: throttle up / down, yaw |
| ↑ ↓ ← → | right stick: nose down / up, roll |
| Enter, Esc, Ctrl + R, C | start, continue or fly again, pause, reset, next camera |
| 1, 2 | manual / acro, stabilised / angle |
| T G, F, B, X | pitch trim, flaps, brake (hold), arm |

With a transmitter its sticks fly the aircraft. The throttle keys still work: they take the throttle over from where the stick is, and the stick takes it back when you move it. The other keys work as long as no switch is assigned to the same function. A transmitter usually has no brake channel; the aircraft also stop without one.

## Use the core directly

```python
import jax
from aircraftsim.aircraft import quad_x250
from aircraftsim.fdm.types import Command, Environment
from aircraftsim.fdm.vehicle import substeps

quad, env = quad_x250.build(), Environment.make()
state = quad.hover_state(10.0)
cmd = Command.make(throttle=float(quad.hover_throttle()), roll=0.2, mode=1.0)  # angle mode
state, out = jax.jit(lambda s: substeps(quad, env, s, cmd, jax.random.PRNGKey(0), 1 / 480, 480))(
    state
)
```

Every model parameter (mass, inertia, aero tables, motor constants, controller gains) is a differentiable leaf of the vehicle pytree. `jax.grad` with respect to the vehicle gives parameter sensitivities, for sys-ID or domain-randomization curricula. `fdm/trim.py` solves straight-and-level trim with exact Jacobians and linearizes the dynamics.

## Tests

```bash
uv run pytest              # 20 to 30 min on a laptop CPU (325 tests)
```

The suite enforces the core's design rules on every model:
- `check_grads` against finite differences
- NaN-free gradients at edge states (on the ground, zero airspeed, inverted, deep stall)
- `jit` and `vmap` over thousands of environments
- flight sanity: trim holds, control response signs, angle mode settles

It also compares the C172P with values recorded from JSBSim, checks crash detection against drop tests, checks that every link in the docs resolves, and covers the viewer, recorder and WebSocket API, the aircraft editor, the controller designer and the wind tunnel (with OpenFOAM, if it is installed).

To regenerate the documentation figures after a model change: `uv run python tools/make_figures.py` (needs the `tools` extra). Tests run on CPU by default (`JAX_PLATFORMS=cpu`).

## Layout

```
src/aircraftsim/
  fdm/          differentiable core: rigid body, integrators, atmosphere, ground contact,
                actuators, batteries and motors, trim; models/ fixed_wing, multirotor, assembled,
                jsbsim_aero
  aircraft/     sample vehicles (+ data/c172p.json from JSBSim; data/flying_wing.json from the
                CFD fit and AeroSandbox, the CFD runs in data/flying_wing_cfd.json); shipped/ has
                aircraft in the editor's format, each with a SOURCES.md
  control/      flight code of your own: channels, Python / C++ / JAX, examples, ArduPilot adapters
  sources/      live sources for the viewer (JAX FDM, ArduPilot's)
  hangar/       your own aircraft: STL import, weights, parts catalogue, aerodynamic estimate,
                wind tunnel (OpenFOAM), quad controller designs
  app/          live session (pacing, failsafe, recording), ArduPilot bridge, CLI
  viz/          FastAPI/WebSocket server, recorder, browser viewer (three.js, vendored)
  sim/          worlds, obstacles, gates, races, crash / touchdown detection (game layer)
docs/           software outline; writing-controllers.md and making-maps.md (guides); concepts/ (model concepts, normative)
media/          documentation figures (generated by tools/make_figures.py)
tools/          gen_flying_wing_aero.py, make_flying_wing_stl.py, make_small_planes.py,
                make_mini_talon.py, make_editable.py, train_quad_net.py, make_figures.py
hangar/         your own aircraft (made by the editor, not in git)
controllers/    your own controllers (not in git)
maps/           your own maps (not in git)
tests/
research/       research summary
```

## Licenses

Code in this repository: not yet chosen. Bundled and used third-party material:
- three.js r188 with OrbitControls and TransformControls (MIT), vendored in `viz/static/vendor/three/`
- the hangar picture behind the aircraft from Poly Haven (CC0), see [SOURCES.md](src/aircraftsim/viz/static/img/SOURCES.md)
- measured data of four propellers from the UIUC Propeller Data Site (J. B. Brandt, R. W. Deters, G. K. Ananda, O. D. Dantsker, M. S. Selig, University of Illinois at Urbana-Champaign), in `hangar/parts/`; the site states no licence and asks to be cited
- OpenFOAM (GPL-3.0), installed separately and run as a program of its own
- the C172P data in `aircraft/data/c172p.json`, derived from JSBSim's aircraft library (LGPL-2.1)
