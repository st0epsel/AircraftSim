# AircraftSim

A flight simulator for fixed-wing aircraft and multirotors, built to train controllers: classical control now, RL and gradient-based (BPTT) training later. The flight-dynamics core is written in JAX and is differentiable end to end. One pure `step(vehicle, env, state, command, key, dt)` gives you `jit`, `vmap` (thousands of parallel envs) and `grad` through whole rollouts. It runs on CPU, and on an NVIDIA GPU via the optional CUDA extra. A browser viewer shows a live flying feed, a 3D trajectory cube and a 2D top view. You fly with an RC transmitter over USB (tested setup: Radiomaster Pocket, EdgeTX).

Background and design choices: [research/flight-simulation-research.md](research/flight-simulation-research.md).
How the code is organised (layers, data flow, conventions, protocol): [docs/software-outline.md](docs/software-outline.md).
What the models compute and why (dynamics, aerodynamics and ground effect, turbulence, contact and crashes, integration, rotors, JSBSim): [docs/concepts/](docs/concepts/README.md).

## Status

| Vehicle | Model | Notes |
|---|---|---|
| `aerosonde` | Aerosonde UAV, linear derivatives + sigmoid post-stall blend (Beard & McLain) | Electric prop; manual and stabilized modes; air or runway spawn |
| `quad_x250` | 250-class quad-X, rotor drag, motor lag, rotor inertia | Onboard Acro (rates) and Angle (self-level) controller in JAX, selected by the mode switch; air or ground spawn |
| `quad_x250_acro`, `quad_x250_angle` | The same quad, locked to Acro or Angle | The transmitter's mode switch is ignored |
| `flying_wing` | 1.24 m, 0.85 kg flying wing (SD7037, 24° sweep, 4° dihedral); two reflex-rigged elevons, winglets, rear-mounted pusher, belly skids | Lift, drag and moment fitted to the design's CFD, damping and lateral derivatives from AeroSandbox (VLM + NeuralFoil, `tools/gen_flying_wing_aero.py`); air, hand-launch or ground spawn |
| `c172p` | Cessna 172P imported from JSBSim's XML (aero tables, mass, gear, prop) | Validated against JSBSim: aero forces within 1e-4 q̄S, trim within 0.03°, short-period / roll responses within a few % |
| `jsbsim_c172p` | JSBSim itself (reference, not differentiable) | Side-by-side comparison in the viewer |

All vehicles report touchdowns and show a **CRASH** banner on a hard landing or structure strike. It is display only for now: the simulation carries on (see [ground contact and crashes](docs/concepts/ground-contact-and-crashes.md)). Fixed-wing ground effect is modelled for all three aircraft.

Each vehicle has a **gate** (a red-and-white frame) ahead of its air spawn. Flying through it raises a flag in the sim and a notification in the viewer; there is no scoring yet ([gates and approach aids](docs/concepts/gates.md)). A **shadow dot** below the aircraft helps judge height on approach.

Planned next: an RC trainer with AeroSandbox-generated tables, and the training groundwork (sensors and delays, domain-randomization distributions, TBPTT rollouts, Gymnasium adapter).

## Install

Requires Linux or WSL2 (Ubuntu), Python 3.12 and [uv](https://docs.astral.sh/uv/). Native Windows should also work, but it isn't tested.

```bash
uv sync                    # CPU (laptop, Xeon server)
uv sync --extra cuda       # + CUDA 12 JAX (Tower PC, RTX GPU under WSL2)
uv sync --extra tools      # + AeroSandbox and matplotlib: aero generation, documentation figures
```

## Fly

```bash
uv run aircraftsim fly                         # Aerosonde, in the air
uv run aircraftsim fly --vehicle quad_x250 --spawn ground
uv run aircraftsim fly --vehicle flying_wing --spawn launch   # hand launch at 11 m/s
uv run aircraftsim list                        # all vehicles
```

Open **http://localhost:8000** in Chrome or Edge on Windows. WSL2 forwards localhost, so the browser on Windows talks to the simulator in WSL. The browser reads the transmitter and streams the sticks back to the sim, so no USB passthrough into WSL is needed.

The sim freezes ("HOLD") until a browser is connected and sending controls. If controls stop for more than 0.25 s, the failsafe engages: neutral sticks, stabilized/angle mode, throttle cut. After 1 s without controls the sim freezes again. Every flight is recorded to `logs/` and appears in the 3D Cube and Top View tabs.

**Headless server:** run `aircraftsim fly` on the server and tunnel the port with `ssh -L 8000:localhost:8000 <server>`. Alternatively, write logs there and view them later with `uv run aircraftsim view logs/`.

### Radiomaster Pocket (EdgeTX) setup

1. Plug in USB and choose **USB Joystick (HID)** on the radio. In the model's USB Joystick settings, **Classic** mode is enough (replug after changing it).
2. Default channel mapping (AETR): CH1 roll, CH2 pitch, CH3 throttle, CH4 yaw, CH5 arm, CH6 flight mode. The **Gamepad** tab shows the live axes and lets you remap, invert and set deadband or expo. Settings are saved in the browser.
3. Click **Calibrate** once, move every stick and switch through its full range, centre the sticks, then click **Done**. This also corrects EdgeTX's slightly asymmetric centre.

Keyboard fallback: arrows = roll/pitch, A/D = yaw, W/S = throttle, B = brake, F = flaps, 1/2 = manual/acro vs stabilized/angle, X = arm, T/G = pitch trim, R = reset, Space = pause, C = camera (chase, RC pilot on the ground, cockpit, orbit).

## Use the core directly

```python
import jax
from aircraftsim.aircraft import quad_x250
from aircraftsim.fdm.types import Command, Environment
from aircraftsim.fdm.vehicle import substeps

quad, env = quad_x250.build(), Environment.make()
state = quad.hover_state(10.0)
cmd = Command.make(throttle=float(quad.hover_throttle()), roll=0.2, mode=1.0)   # angle mode
state, out = jax.jit(lambda s: substeps(quad, env, s, cmd, jax.random.PRNGKey(0), 1 / 480, 480))(state)
```

Every model parameter (mass, inertia, aero tables, motor constants, controller gains) is a differentiable leaf of the vehicle pytree. `jax.grad` with respect to the vehicle gives parameter sensitivities, for sys-ID or domain-randomization curricula. `fdm/trim.py` solves straight-and-level trim with exact Jacobians and linearizes the dynamics.

## Tests

```bash
uv run pytest              # ~7 min on a laptop CPU (132 tests)
```

The suite enforces the core's design rules on every model:
- `check_grads` against finite differences
- NaN-free gradients at edge states (on the ground, zero airspeed, inverted, deep stall)
- `jit` and `vmap` over thousands of environments
- flight sanity: trim holds, control response signs, angle mode settles

It also compares the C172P against JSBSim, checks crash detection against drop tests, checks that every link in the docs resolves, and covers the viewer, recorder and WebSocket API.

To regenerate the documentation figures after a model change: `uv run python tools/make_figures.py` (needs the `tools` extra). Tests run on CPU by default (`JAX_PLATFORMS=cpu`).

## Layout

```
src/aircraftsim/
  fdm/          differentiable core: rigid body, integrators, atmosphere, ground contact,
                actuators, trim; models/ fixed_wing, multirotor, jsbsim_aero
  aircraft/     sample vehicles (+ data/c172p.json from JSBSim; data/flying_wing.json from the
                CFD fit and AeroSandbox, the CFD runs in data/flying_wing_cfd.json)
  importers/    JSBSim XML -> JSON spec
  sources/      live sources for the viewer (JAX FDM, JSBSim)
  app/          live session (pacing, failsafe, recording) and CLI
  viz/          FastAPI/WebSocket server, recorder, browser viewer (three.js, vendored)
  sim/          crash / touchdown detection, fly-through gates (game layer)
docs/           software outline; concepts/ (model concepts, normative)
media/          documentation figures (generated by tools/make_figures.py)
tools/          jsbsim_import.py, gen_flying_wing_aero.py, make_figures.py
tests/
research/       research summary
```

## Licenses

Code in this repository: not yet chosen. Bundled and used third-party material:
- three.js (MIT), vendored in `viz/static/vendor/three/`
- JSBSim (LGPL-2.1), installed as a Python package and used as a reference
- the C172P data in `aircraft/data/c172p.json`, derived from JSBSim's aircraft library (LGPL-2.1)
