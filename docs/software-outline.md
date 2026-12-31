# AircraftSim software outline

This document describes how AircraftSim is put together: which parts exist, what each one is responsible for, how data moves between them, and which conventions hold everywhere. It covers the code as of step 1 (hand-flying sample models) with the aircraft editor. Other documents cover:
- **what the models compute and why**: the [model concepts](concepts/README.md) — [vehicle dynamics](concepts/vehicle-dynamics.md), [aerodynamics](concepts/aerodynamics.md), [atmosphere and turbulence](concepts/atmosphere-and-turbulence.md), [ground contact and crashes](concepts/ground-contact-and-crashes.md), [integration](concepts/integration.md), [rotors and propellers](concepts/rotors-and-propellers.md), [electric power](concepts/electric-power.md), [aircraft editor](concepts/aircraft-editor.md), [wind tunnel](concepts/wind-tunnel.md), [JSBSim](concepts/jsbsim.md). These pages are the specification: when a concept changes, the page changes first and the code follows;
- the literature behind them: [research/flight-simulation-research.md](../research/flight-simulation-research.md);
- installing and flying: the [README](../README.md).

## 1. The system at a glance

AircraftSim has three layers:

1. **A differentiable flight-dynamics core** (`fdm/`), written in JAX. It is one pure step function plus the vehicle models. It knows nothing about networking, rendering or wall-clock time.
2. **A live application** (`app/`, `sources/`). It steps the core in real time, applies the control failsafe and records flights.
3. **A browser viewer** (`viz/`). It renders the flight, reads the RC transmitter through the Gamepad API and sends the sticks back.

```
 Windows browser (Chrome / Edge)                       WSL2 / Linux (Python)
┌────────────────────────────────┐                   ┌────────────────────────────────────────────────┐
│ gamepad.js  Pocket/keyboard    │  ControlFrame     │ viz/server.py   FastAPI + WebSocket /ws/live   │
│   └─> app.js main loop ────────┼──── ~60 Hz ──────>│   └─> app/live.py  LiveSession                 │
│                                │                   │         pacing 60 Hz, failsafe/HOLD, recorder  │
│ views/live.js    3D feed + HUD │  StateFrame       │                                                │
│ views/cube.js    3D cube       │<──── 60 Hz ───────┤         └─> sources/  FDMSource | JSBSimSource │
│ views/topview.js 2D top view   │                   │               └─> fdm/  step(), vehicle models │
│ store.js  trajectories         │  GET /api/logs    │                                                │
│                                │<──────────────────┤ viz/recorder.py  logs/*.jsonl.gz, *.npz        │
└────────────────────────────────┘                   └────────────────────────────────────────────────┘

 Offline:  JSBSim XML ──importers/jsbsim.py──> aircraft/data/c172p.json ──aircraft/c172p.py──> Vehicle pytree
 Editor:   STL + components ──hangar/──> hangar/<name>/*.json ──hangar/build.py──> Vehicle pytree
```

The core is used the same way everywhere. The live app calls it for one vehicle at 60 frames per second. A training script would call it under `jax.vmap` for thousands of vehicles, or under `jax.grad` through a whole rollout. `control.loop.rollout` does the second with a controller in the loop; `tools/train_quad_net.py` is an example.

## 2. Repository layout

```
pyproject.toml              dependencies (jax CPU by default; extras: cuda, editor, tools), ruff, pytest
README.md                   install, fly, Pocket setup
docs/software-outline.md    this document
docs/concepts/              model concepts (normative; each page ends with a Status table)
docs/writing-controllers.md guide to flight code of your own, up to ArduPilot
media/                      figures for docs/concepts (generated) + figures.json (quoted numbers)
research/                   research summary; thesis PDF (reference for the later RL/BPTT API)
tools/jsbsim_import.py      CLI: JSBSim aircraft -> aircraft/data/<model>.json
tools/gen_flying_wing_aero.py   CFD fit + AeroSandbox (VLM + NeuralFoil) -> aircraft/data/flying_wing.json
tools/make_figures.py       regenerates media/*.png from the current models
tools/airfoil_benchmark.py      quick estimate and OpenFOAM against measured airfoils
tools/make_flying_wing_stl.py   the built-in flying wing as STL files, to test editor and wind tunnel
tools/make_small_planes.py  model, weights and aerodynamics of the aircraft in aircraft/shipped/
tools/make_editable.py      the aircraft in Python in the editor's format, in aircraft/shipped/
tools/train_quad_net.py     trains the network of control/examples/quad_net.py in the closed loop
tools/make_mini_talon.py    an X-UAV Mini Talon for the hangar, from ArduPilot's simulator model
hangar/                     your own aircraft and controller designs (made by the editor, not in git)
controllers/                your own flight code (not in git)
maps/                       your own maps (not in git)
landscapes/                 real terrain for maps, made by the map loader (not in git)
tests/                      pytest suite (runs CPU-only by default)
src/aircraftsim/
  frames.py                 NED/FRD <-> three.js conversion (the only Python definition)
  fdm/                      differentiable core (JAX only; no NumPy inside the step)
    types.py                SimState, Command, Environment pytrees
    vehicle.py              Vehicle base class, air_data(), step(), substeps()
    rigid_body.py           RigidBodyState, 6-DOF equations of motion, inertia_matrix()
    integrators.py          RK4 and explicit Euler on pytrees
    rotations.py            quaternion / DCM / Euler helpers
    smooth.py               NaN-safe and smooth primitives (safe_norm, softplus, soft_clip, ...)
    interp.py               differentiable 1-D and 2-D (linear, cubic Hermite) and N-D interpolation
    power.py                LiPo battery, N brushless motors with propellers, supply of a quad's rotors
    atmosphere.py           ISA, Dryden-like keyed turbulence
    ground.py               soft spring-damper contact points with smooth friction and brakes;
                            reports per-point depth and vertical speed (diagnostics only)
    actuators.py            first-order servo lag with a rate limit, smooth command limits
    trim.py                 differentiable trim (Levenberg-Marquardt + jacfwd), linearize()
    models/
      airframe.py           Airframe: every aircraft of the editor. Wing optional, any number of motors,
                            tilt mounts; its controller for hover, transition and wing flight
      fixed_wing.py         FixedWing vehicle (optional surface mixer, e.g. elevons);
                            LinearAero (incl. ground effect), TableAero; Electric/PistonPropulsion
      jsbsim_aero.py        JSBSimAero: imported JSBSim function trees evaluated in JAX
      multirotor.py         Multirotor vehicle with onboard Acro/Angle controller and mixer,
                            optional battery
      assembled.py          AssembledAircraft: aircraft from the editor; SweepAero (tables over
                            alpha and beta, one per control surface), PlateBody beyond them
  aircraft/                 sample vehicles: aerosonde, quad_x250 (+ Acro/Angle presets),
                            flying_wing (+ data/flying_wing.json, data/flying_wing_cfd.json),
                            c172p (+ data/c172p.json)
    shipped/                all aircraft that come with the program, in the format of the editor
                            (5.1), with sources
    __init__.py             REGISTRY of AircraftEntry (builder, visual, spawns, crash limits,
                            description), lookup() and entries() with your own aircraft, stats()
  hangar/                   your own aircraft (no JAX needed to edit; see 5.1)
    hover.py                can it hover, tilt mounts, share of the torques among the motors
    setups.py, setups/*.json  control setups: outputs, table, values, routing
    spec.py                 file format aircraft.json (pydantic), folders, load / save / delete
    stl.py, mass.py         read STL, split into bodies, units and axes; volume, centre, inertia
    surfaces.py             sections of wings and fins, hinge lines
    solids.py               cuts drawn control surfaces out of a wing and turns them (Manifold)
    importer.py             import a model, suggest roles and control surfaces, new parts
    parts.py, parts/*.json  catalogue of motors, ESCs, batteries, servos, propellers; UIUC download
    airflow.py              which bodies and components are in the airflow, and their shapes
    vlm.py, estimate.py     quick estimate: vortex lattice + section data (needs extra "editor")
    tunnel/                 wind tunnel: base.py (interface), openfoam.py, sweep.py, fit.py,
                            picture.py (what the flow looks like, for the editor),
                            grid.py (mesh settings, forecast, pictures of the mesh),
                            experiments.py (which points, their order, what each starts from),
                            states.py (a flow at another speed or on another mesh)
    ranges.py, benchmark.json
                            how uncertain stall and drag are, flying at either end of it,
                            random aircraft for training
    build.py                spec + aerodynamics -> vehicle, contacts, crash limits, report
    controllers.py          shared values of the hover controller as files
    tuning.py               step responses, margins, damping, suggested values
    jobs.py                 estimate and wind tunnel as background processes
  control/                  flight code of the user (concepts/signal-channels.md)
    channels.py             the channels and commands, their places in one flat vector
    loop.py                 closed loop in JAX: JaxController, rollout() for training
    diagram.py              block diagrams: files, order and sizes, the diagram as a JaxController
                            (concepts/block-diagrams.md)
    blocks.py, sensors.py   the ready-made blocks; noise, bias, delay and rate of the sensors
    functions.py            functions of the user as blocks (controllers/blocks/)
    node.py                 Python scripts: @node, Sub, Pub, param; also their process
    program.py              files, compiling C++, processes, limits
    flying.py               switching it on and off in flight, time limits
    export.py               a trained network as a C++ header
    cpp/                    flight_code.h (the interface), host.cpp (the process here),
                            ardupilot/ (adapters for Copter and Plane, install.py)
    examples/               controllers to fly or copy
  importers/jsbsim.py       JSBSim XML parser -> JSON spec
  sources/                  things that produce StateFrames for the live app
    base.py                 SimSource protocol
    fdm_source.py           the JAX core, jit-compiled, one vehicle
    jsbsim_source.py        JSBSim itself (non-differentiable reference)
  app/
    cli.py                  `aircraftsim fly | view | list | tunnel | sitl`
    live.py                 LiveSession: real-time loop, failsafe, HOLD, recording
    sitl.py                 bridge: ArduPilot's firmware steps the simulation over UDP
  viz/
    protocol.py             StateFrame, ControlFrame, VehicleInfo (pydantic)
    server.py               FastAPI app: static files, log API, WebSocket
    hangar_api.py           routes of the aircraft editor and the controller designer
    diagrams_api.py         routes of the block diagrams
    maps_api.py             routes and hints of the map files
    setups_api.py           routes of the control setups and the files of flight code
    recorder.py             flight logs (.jsonl.gz) with kept maps and aircraft, .npz batch logs
    runs.py                 finished race runs; what ghosts and lines can show
    static/                 browser viewer (no build step; three.js vendored)
  sim/crash.py              crash / touchdown detection (game layer, outside the core)
  sim/gates.py              fly-through gates: passage detection (game layer)
  sim/obstacles.py          boxes and cylinders, strike detection (game layer)
  sim/worlds.py             what a world is: obstacles, race course, decoration
  sim/landscape.py          real terrain: heights, and strikes with ground, trees and houses
  sim/maps.py               map files: format, rules, checks with line numbers, kept versions
  maps/*.json               the maps that come with the program, and their JSON schema
  sim/race.py               race rules, clock and splits, course line, computed ghost (game layer)
  sim/, envs/               (otherwise empty: planned rollout, distributions, costs, Gym envs)
```

## 3. The differentiable core (`fdm/`)

### 3.1 One pure function

Everything builds on this function in [fdm/vehicle.py](../src/aircraftsim/fdm/vehicle.py):

```python
state_next, outputs = step(vehicle, env, state, cmd, key, dt, integrator="rk4")
```

`substeps(vehicle, env, state, cmd, key, dt, n, peaks=None)` runs `n` steps under a constant command (zero-order hold) with `lax.scan` and returns the final state and the outputs of the last substep. If `peaks(outputs)` is given, its element-wise maximum over the `n` substeps is returned as `outputs["peaks"]`, so short events such as a touchdown spike are not lost between frames.

All arguments are pytrees (`equinox.Module`) or arrays. `step` has no side effects and no hidden state, and it contains no Python branching on traced values. So it can be wrapped in `jax.jit`, `jax.vmap` and `jax.grad` in any combination.

| Argument | Type | Contents |
|---|---|---|
| `vehicle` | `Vehicle` subclass | Every physical parameter and controller gain is an array leaf, so it is differentiable. Configuration that changes array shapes or code paths is a static field, e.g. `name`, `kind`, the JSBSim function-tree structure. |
| `env` | `Environment` | Gravity, steady wind (NED), turbulence intensity and length scales, ground height, origin altitude, ISA temperature offset, and an external force and moment perturbation (zero by default). |
| `state` | `SimState` | See 3.2. |
| `cmd` | `Command` | Normalised like an RC transmitter; see 3.4. |
| `key` | PRNG key | Drives the turbulence. Randomness only ever comes from explicit keys. |
| `dt` | float | Fixed physics step. |

### 3.2 State

```
SimState
  rb    RigidBodyState   pos (3) NED [m], vel (3) body-axis [m/s],
                         quat (4) body->NED scalar-first, omega (3) body rates [rad/s]
  act   (n_act,)         actuator states: surface deflections [rad] or rotor speeds [rad/s]
  ext   (n_ext,)         other continuous states (propeller speed, aero filter states)
  ctrl  (n_ctrl,)        discrete onboard-controller states (integrators)
  gust  (3,)             turbulence velocity, NED [m/s]
  t     ()               simulation time [s]
```

RK4 integrates `rb`, `act` and `ext`. The vehicle's controller updates `ctrl` once per step. The keyed turbulence filter updates `gust`.

### 3.3 What happens in one step

1. **Controller (zero-order hold).** `vehicle.controller(state, cmd, dt)` returns the actuator command `act_cmd`, the next controller state `ctrl_next`, and diagnostic outputs. It runs once per physics step, not inside the RK4 stages.
2. **Turbulence.** The air data at the start of the step and `key` advance the gust state by one step. The gust is held constant during the step.
3. **Integration.** RK4 integrates `vehicle.dynamics(rb, act, ext, act_cmd, cmd, env, gust)`, which returns the time derivatives of `(rb, act, ext)` plus outputs. The derivatives combine:
   - air data (`air_data()`: relative wind, α, β, q̄, Mach, ISA density, height above ground)
   - aerodynamic, propulsive and ground-contact forces and moments, plus the `Environment` perturbation
   - the rigid-body equations (`rigid_body_derivative`, gravity included)
   - the actuator dynamics
4. **Clean-up.** The quaternion is renormalised and time advances by `dt`.
5. **Outputs.** The dict holds the dynamics outputs from the first RK4 stage (i.e. the state at the *start* of the step), the controller's outputs, and `act_cmd`.

Every vehicle's outputs include: `airspeed, alpha, beta, altitude, height_agl, qbar, mach, euler, vel_ned`. Models add their own entries, e.g. `thrust, surfaces, prop_speed, motor_speed, gear_load, contact_normal, contact_depth, contact_vn, force_b, moment_b, CL, CD, mode`. `contact_depth` and `contact_vn` (per contact point) are diagnostics for crash detection and never feed back into the dynamics. `mode` is the mode the controller actually used (it differs from `cmd.mode` for a mode-locked vehicle).

### 3.4 Conventions (hold everywhere)

- **Frames.** World is NED (north, east, down) on a flat earth with the ground at `env.ground_z` (0 by default). Body axes are FRD (forward, right, down). The quaternion `[w, x, y, z]` rotates body to NED.
- **Units.** SI at every interface. The JSBSim function trees are evaluated internally in English units and converted at the boundary.
- **Command** (the same for every vehicle, so the transmitter mapping is universal):
  - `sticks = [roll, pitch, yaw, throttle]`. Roll right, pull back (nose up) and nose right are positive, in [-1, 1]. Throttle is in [0, 1].
  - `mode`: 0 = manual (fixed-wing) or Acro (multirotor); 1 = stabilised (fixed-wing) or Angle (multirotor). The fixed-wing controller blends linearly between the two, so `mode` is differentiable too.
  - `trim = [aileron, elevator, rudder]` offsets, in stick units.
  - `aux = [brake, flaps, arm, spare]`, each in [0, 1]. `arm = 0` cuts the motor command.
- **Surface signs** (Beard & McLain, same as JSBSim): +aileron rolls right, +elevator pitches nose-down, +rudder yaws nose-left. The controller maps sticks to these signs.

### 3.5 Differentiability rules

The core follows these rules, and the tests enforce them:

1. The step is a pure function of pytrees.
2. Parameters are differentiable leaves. Static configuration is kept separate.
3. No Python control flow on traced values (use `jnp.where`, `lax.scan`, `lax.switch`).
4. Physics is smooth: sigmoid stall blends, `softplus` contact, `soft_clip` saturation, tanh-like friction.
5. Gradients are NaN-safe (`safe_norm`, `safe_atan2`, `safe_sqrt`, no Euler singularities in the core).
6. Table lookup is differentiable (multilinear, or C¹ cubic Hermite).
7. Fixed-step integration.
8. Randomness comes only from explicit PRNG keys.
9. Episode logic (resets, termination) stays outside the core.
10. float32 by default; float64 for validation (the `x64` test fixture).
11. Enforced by tests: `check_grads` against finite differences, NaN-free gradients at edge states (on the ground, zero airspeed, inverted, deep stall), `jit` and `vmap`.

Hard clamps are allowed only where they are documented, e.g. the ISA altitude range and the table extrapolation limits.

### 3.6 Supporting modules

| Module | Provides |
|---|---|
| `rigid_body.py` | Newton-Euler in body axes: `p' = R v`, `v' = F/m + Rᵀg − ω×v`, `q' = ½ q⊗ω`, `ω' = J⁻¹(M − ω×Jω)`. `inertia_matrix()` uses the aerospace sign convention for products of inertia. |
| `integrators.py` | `rk4`, `euler` on arbitrary pytrees: `f(x) -> (x_dot, aux)`. |
| `atmosphere.py` | `isa(h, dT)` (US Std. Atmosphere 1976, −1 to 20 km); `turbulence_step`, a first-order Gauss-Markov approximation of the Dryden spectrum, one filter per axis. |
| `ground.py` | `ContactParams` (points, stiffness, damping, rolling, lateral and brake friction, steering); `contact_wrench()` with a softplus normal force that never pulls and smooth friction. `make_contacts`, `concat_contacts` build contact sets. |
| `actuators.py` | `first_order_rate_limited` (servo lag plus rate limit), `limit_command` (smooth deflection limits). |
| `smooth.py` | `safe_*`, `smooth_abs/sign/min/max`, `softplus`, `soft_clip`, `tanh_saturate`, `wrap_angle`; `hard_clip` for documented exceptions. |
| `interp.py` | `interp1d`, `interp1d_cubic`, `interp2d_cubic`, `interpnd` (clamped). |
| `power.py` | `Battery` (charge, voltage under load, cut-off), `ElectricDrive` (N motors with propellers, ESC limits), `RotorSupply` (what a battery leaves for a quad's rotors), `motor_lag`. See [electric power](concepts/electric-power.md). |
| `trim.py` | `trim_fixed_wing(vehicle, airspeed, altitude, env)`: straight-and-level trim. Unknowns are α, β, the three surfaces, throttle and propeller speed; residuals are the six body accelerations and the propeller acceleration. Solved by Levenberg-Marquardt with exact `jacfwd` Jacobians. Returns a `TrimResult` whose `.command()` holds the trim with centred sticks. `linearize()` gives exact continuous-time A and B matrices for LQR or gain design. |

## 4. Vehicle models (`fdm/models/`)

A vehicle is an `equinox.Module` subclass of `Vehicle`. It implements `controller()` and `dynamics()` and declares its state sizes `n_act`, `n_ext` and `n_ctrl`. `make_state(rb, ...)` builds a `SimState` with correctly sized zero vectors.

### 4.1 State layout per model

`Airframe` (4.4) has its own layout: `act` = surfaces [rad], tilt servos [rad], ESC duties 0..1; `ext` = `[propeller speed of every motor..., battery charge]`.

| | `FixedWing` | `Multirotor` |
|---|---|---|
| `act` | physical surface deflections [rad], first-order lag + rate limit: `[δa, δe, δr, δf]`, or `[left, right]` elevons with a surface mixer | rotor speeds ωᵢ [rad/s], first-order motor lag |
| `ext` | `[Ω_prop]`, plus the aero model's states (JSBSim: α-lag filter, stall-hysteresis flag) | empty, or the battery's charge |
| `ctrl` | pitch-hold integrator | 3 rate-loop integrators, 3 low-passed rates (for D) |
| `act_cmd` | `[physical surfaces..., throttle]` | rotor speed commands |
| modes | 0 manual, 1 stabilised (attitude hold: bank and pitch from the sticks) | 0 Acro (rate curve), 1 Angle (self-levelling, tilt limit) |

### 4.2 `FixedWing` ([fixed_wing.py](../src/aircraftsim/fdm/models/fixed_wing.py))

`FixedWing` is assembled from interchangeable parts:

- **Aerodynamics** (`aero` field). Every aero model implements `forces_moments(ad, omega, act, height_agl, **kw) -> (force_b, moment_b, info)`; `info` contains at least `CL` and `CD`. A model with internal states also defines `n_states` and `initial_states(alpha)`, and returns `info["x_dot"]`.
  - `LinearAero`: Beard & McLain coefficient build-up, with a sigmoid blend to flat-plate lift and drag past the stall, and ground effect on lift and induced drag (`k_ge`, `z_wing`, `sweep_c2`; see [aerodynamics](concepts/aerodynamics.md#4-ground-effect--is-it-respected)). Used by `aerosonde` and `flying_wing`.
  - `TableAero`: α-scheduled coefficient tables with cubic interpolation (intended for the RC trainer).
  - `JSBSimAero` ([jsbsim_aero.py](../src/aircraftsim/fdm/models/jsbsim_aero.py)): evaluates an imported JSBSim function tree. The tree structure is static, and every constant and table is a differentiable leaf. Supported ops are `product sum difference quotient abs sin cos pow max min value property table` (1–3-D tables). It adds two smooth states: an α washout filter that provides α̇, and a bistable relaxation that reproduces JSBSim's stall-hysteresis switch differentiably.
- **Propulsion** (`prop` field): `dynamics(Ω, u, throttle, ρ) -> (Ω_dot, thrust, torque)`.
  - `ElectricPropulsion`: DC motor plus a propeller with C_T(J) and C_Q(J), smooth at standstill.
  - `PistonPropulsion`: torque- and power-limited engine with density lapse, viscous friction and a smooth rev limiter, plus tabulated C_T(J) and C_P(J).

  The propeller's gyroscopic moment `−ω × H_prop` and its reaction torque are applied in `FixedWing.dynamics`.
- **Surface mixer** (`surface_mix`, `surface_unmix`, optional). Controllers and aero models work with the four virtual surfaces `[δa, δe, δr, δf]`. The mixer maps them onto the physical actuators, e.g. elevons `left = δe + δa`, `right = δe − δa`. Limits, lag and rate apply per physical surface. See [vehicle dynamics](concepts/vehicle-dynamics.md#surface-mixer-elevons).
- **Ground contact** (`contacts`): gear points (tricycle wheels with nose-wheel steering from the yaw stick and brakes from `aux[0]`, or belly skids) plus structure points (wing tips, nose, tail, ...) that only matter for crashes.
- **Gains** (`FixedWingGains`): surface limits and stabilised-mode gains.

### 4.3 `Multirotor` ([multirotor.py](../src/aircraftsim/fdm/models/multirotor.py))

The physics covers:
- per-rotor thrust `k_T ω²` and drag torque `k_Q ω²`, with a first-order motor lag
- rotor inertia: the yaw kick when a rotor speeds up, and the gyroscopic moment
- rotor drag ∝ Σω · v_xy, quadratic body drag and rotational damping
- skid contact points: landing pads, plus top points for crashes

The onboard flight controller, written in JAX inside the step, does the following:
- **Acro** maps the sticks through an RC-style rate curve. **Angle** turns a tilt-error vector into rate setpoints, with no Euler singularity, so it recovers from inverted.
- A PI rate loop, optionally with D on the low-passed measured rate, is scaled by the controller's *own* inertia estimate (`gains.inertia_est`). Randomising the plant therefore doesn't silently retune the controller.
- The mixer works in physical units: an allocation solve over 4 rotors. Smooth airmode gives torques priority over collective thrust near saturation. It is active above about 3 % throttle, so an armed quad doesn't hop on the ground.
- `mode_lock` (static field): `None` takes the mode from `cmd.mode`; `0.0` or `1.0` locks the controller to Acro or Angle whatever the transmitter sends.

With a battery (`supply`), its voltage under load limits the rotor speed. Without one the rotors always reach what the controller asks for.

The physics and the non-linear curves are in [rotors and propellers](concepts/rotors-and-propellers.md), and so is [how to design the controller's values](concepts/rotors-and-propellers.md#6-designing-the-controller).

### 4.4 `AssembledAircraft` ([assembled.py](../src/aircraftsim/fdm/models/assembled.py))

What the editor builds for aeroplanes: a `FixedWing` with
- `SweepAero`: smooth tables over α and β, rate derivatives over α, and one table per *physical* control surface over α and deflection. All are about a point fixed in the airframe, so moving the centre of gravity needs no new tables. Beyond the tables it blends into flat plates (`PlateBody`);
- `ElectricDrive`: any number of motors, each with position, direction and sense of rotation. Surfaces behind a propeller feel its slipstream;
- an optional battery. `entry.build(battery=False)` leaves it out, and with it one state: useful for training.

### 4.4 `Airframe` ([airframe.py](../src/aircraftsim/fdm/models/airframe.py))

The model of all aircraft from the editor. There is no aeroplane or quad variant: `glides` and `hovers` (static) follow from the parts. What the sticks do is a pytree of its own, `Law`: the table of a direct setup, the gains for hover and for wing flight, the mode lock and the airspeeds of the transition. All its leaves are arrays, so **another control setup is another `Law`**, and needs no compiling. The concepts are in [control setups](concepts/control-setups.md). `from_torque()` and `from_actuators()` are the entries for flight code. `FixedWing` and `Multirotor` remain for the aircraft written in Python and as a reference in the tests.

## 5. Sample aircraft (`aircraft/`)

Each sample is a module with a `build()` function that returns a vehicle pytree, and a `VISUAL` dict of shape parameters for the viewer's procedural mesh. [aircraft/\_\_init\_\_.py](../src/aircraftsim/aircraft/__init__.py) collects them in `REGISTRY`, a dict of `AircraftEntry` items with these fields:
- `name`, `title`, `kind` (`"fixed_wing"` or `"multirotor"`)
- `build`, `visual`
- `cruise_speed` and `spawn_altitude` for the air spawn
- `physics_hz`
- `spawns`: any of `air`, `runway` / `ground`, `launch`
- `launch_speed`, `launch_height` for the `launch` spawn (a hand launch: trimmed at that speed and height)
- `crash`: the `CrashLimits` (point names, which points are gear, sink and load limits)
- `description`: one or two sentences for the start screen

`stats(name)` returns the basic characteristics shown there (mass, span, wing area, wing loading, cruise speed, or motor distance and thrust-to-weight). They are read from the built model, so they cannot disagree with it.

The aircraft written in Python are references for tests ([5.1](#51-aircraft-files-hangar) has what flies in the app):

| Name | Model | Source of the numbers | Physics rate | Spawns |
|---|---|---|---|---|
| `aerosonde` | `FixedWing` + `LinearAero` + `ElectricPropulsion` | Beard & McLain; tricycle gear added | 240 Hz | air (25 m/s, 150 m), runway |
| `quad_x250` | `Multirotor`, quad-X, 0.6 kg; Acro/Angle from the mode switch | Typical 5-inch racer values | 480 Hz | air (hover at 10 m), ground |
| `quad_x250_acro`, `quad_x250_angle` | the same quad with `mode_lock` = Acro or Angle | — | 480 Hz | air, ground |
| `flying_wing` | `FixedWing` + `LinearAero` + `ElectricPropulsion`, 1.24 m span, 0.85 kg, SD7037, 24° sweep, 6° dihedral, two reflex-rigged elevons (surface mixer), winglets, rear-mounted pusher, belly skids | Lift, drag, moment fitted to the design's CFD; rates, lateral and elevons from AeroSandbox VLM + NeuralFoil (`tools/gen_flying_wing_aero.py`); mass from a component build-up | 240 Hz | air (14 m/s, 60 m), launch (11 m/s at 1.8 m), ground |
| `c172p` | `FixedWing` + `JSBSimAero` + `PistonPropulsion` | Imported from JSBSim's c172p (aero, mass, inertia, gear, prop, surface limits); engine fit to JSBSim | 240 Hz | air (50 m/s, 300 m), runway |
| `jsbsim_c172p` | JSBSim itself, not in `REGISTRY` | `sources/jsbsim_source.py` | — | air, runway |

The registry has an optional slot for `rc_trainer`, which is planned. Modules that fail to import are skipped, so a half-finished sample doesn't break the app.

**Adding a vehicle:** build it in the editor. Only for a new kind of flight model, in Python:
1. Write `aircraft/<name>.py` with `build()` and `VISUAL`. Reuse an existing aero or propulsion model, or add one that follows the interfaces in 4.2.
2. Add an `AircraftEntry` in `_registry()`.
3. Give it `CrashLimits` (gear and structure points, `vn_gear`, `vn_structure`, `load_factor`), consistent with a drop test as described in [ground contact and crashes](concepts/ground-contact-and-crashes.md#3-why-sink-rate-first-load-factor-second).
4. Copy the test pattern from `tests/test_fixed_wing.py`, `tests/test_flying_wing.py` or `tests/test_multirotor.py`: trim or hover, response signs, `check_grads`, edge-state NaN checks, `vmap`. Add it to `test_sink_rate_governs_gear_touchdowns` in `tests/test_crash.py`.

### 5.1 Aircraft files (`hangar/`)

`lookup(name)` returns the entry of an aircraft, `entries()` all that can fly. All of them have the same format and go through the same code. An aircraft is built again when one of its files has changed. Those in `aircraft/shipped/` are never written to: before the first change, `spec.take(name)` copies the folder into the hangar, and a folder there goes before the shipped one of the same name. Deleting it brings the original back. `REGISTRY` has the aircraft that exist as Python modules too. They don't fly in the app; tests compare with them, and `tools/make_editable.py` writes their shipped version.

Each one is a folder `hangar/<name>/`:

| File | Contents |
|---|---|
| `aircraft.json` | everything the user entered: roles and weights of the bodies, components, control surfaces, mixing, zero-points, own mesh and experiments of the wind tunnel, laminar correction (`laminar`), which end of the uncertainty to fly (`fly_as`) |
| `source/`, `mesh.npz` | the imported STL files; all bodies in editor axes (x forward, y right, z down, metres) |
| `aero_estimate.json`, `aero_tunnel.json` | aerodynamic tables of the quick estimate and of the wind tunnel, in the same format |
| `cfd/sweep.json`, `cfd/tests.json` | every finished wind-tunnel point, so that a sweep can continue; single tests |
| `cfd/flow/*.bin` | pictures of the flow at the points, and of the meshes (`grid_*.bin`) |

`aircraft.json` has a `format` number, now 6. Older files are converted when they are read (`spec.load`) and stored in the new format at the next change.

`hangar/parts/*.json` are the propellers and ballast weights the user has kept for other aircraft. `hangar/controllers/<name>.json` are shared values of the hover controller, An aircraft has its control setups in `aircraft.json` (`setups`, `setup`: the default one); `hangar/setups/<name>.json` is an older place for those of shipped aircraft, still read. The concepts are in [aircraft editor](concepts/aircraft-editor.md) and [wind tunnel](concepts/wind-tunnel.md).

## 6. JSBSim import pipeline

```
JSBSim pip package (aircraft/c172p/*.xml, engine/*.xml)
   │  importers/jsbsim.py   parse <aerodynamics> function trees and tables, <metrics>,
   │                        <ground_reactions>, <propulsion> (prop C_T/C_P, inertia),
   │                        <flight_control> limits; mass/CG/inertia from a JSBSim instance
   ▼
aircraft/data/c172p.json    SI units and FRD body axes relative to the CG (aero trees stay English)
   │  aircraft/c172p.py     build(): JSBSimAero.from_spec + PistonPropulsion + contacts + gains
   ▼
FixedWing pytree
```

Regenerate with `uv run python tools/jsbsim_import.py c172p`. The output is reproducible, and a test checks that the shipped JSON equals a fresh import. JSBSim's structural frame (x aft, z up, inches) is converted to body axes (x forward, z down, metres). This flips the signs of two products of inertia. The details are documented in the importer's docstring.

JSBSim stays a **reference oracle only**. It is never part of the differentiable graph. What JSBSim computes per time step, its units, and how our c172p differs from it are described in [concepts/jsbsim.md](concepts/jsbsim.md).

## 7. Live application

### 7.1 Command line ([app/cli.py](../src/aircraftsim/app/cli.py))

| Command | Does |
|---|---|
| `aircraftsim fly [--vehicle NAME] [--spawn gate\|floor\|air\|runway\|launch\|ground] [--world NAME] [--port 8000] [--host 127.0.0.1] [--log-dir logs] [--no-record] [--frame-hz 60]` | Compiles the vehicle, then serves the viewer with a live session. |
| `aircraftsim view [LOG_DIR]` | Serves the viewer without a simulation, for browsing recorded logs. |
| `aircraftsim list` | Lists the vehicles. |
| `aircraftsim sitl [--vehicle NAME] [--spawn S] [--motors 1,4,2,3] [--listen 127.0.0.1:9002]` | ArduPilot's own firmware (SITL, `--model JSON`) flies the aircraft. Each of its packets with servo signals makes one physics step and gets the state as an answer. The viewer shows it and passes the sticks on. |
| `aircraftsim tunnel NAME [--mesh coarse\|medium\|fine\|own] [--full] [--cores N] [--parallel N] [--plan]` | Runs or continues the wind tunnel for an own aircraft. `--cores` are the processes per point, `--parallel` the points computed at the same time. `--plan` only shows how much there is to do. `--alpha A [--beta B] [--speed V] [--deflect s1=10 ...]` computes a single test instead, `--mesh-only` only builds the mesh. `--mesh own` takes the settings from the editor. |

All commands take `--hangar FOLDER` for the folder with your own aircraft (default `hangar`); `fly`, `view` and `sitl` also `--maps FOLDER` (default `maps`).

### 7.2 `LiveSession` ([app/live.py](../src/aircraftsim/app/live.py))

The live session runs as an asyncio task inside the web server.
- **Pacing.** `run()` calls `tick()` every 1/60 s. Each tick advances the current source by one frame and broadcasts the messages. If the loop falls more than 0.5 s behind (e.g. while compiling), it resynchronises instead of bursting.
- **Input.** `handle(msg)` processes browser messages (see 8.1).
- **Failsafe and HOLD.** These depend on the age of the last `controls` message:

  | Control age | State | Effect |
  |---|---|---|
  | ≤ 0.25 s | normal | The pilot's `ControlFrame` is used as-is. |
  | 0.25–1 s | **failsafe** | Neutral sticks, throttle 0, stabilised/Angle mode. Trim and arm are kept. |
  | > 1 s, at start-up, and after a `release` message | **HOLD** | The simulation freezes. The last frame is re-broadcast with `hold: true`. |

  The idea: nothing flies open-loop while no one is at the controls, and a short USB or tab glitch doesn't crash the aircraft.
- **Sources** are created on first use and then cached, with `warmup()` run once. Switching vehicles therefore compiles only the first time. An own aircraft is compiled again after a change. `aircraftsim fly` also keeps JAX's compiled code on disk (`~/.cache/aircraftsim/jax`, at most 500 MB), which more than halves the wait for an aircraft that was flown on an earlier day.
- **Loading.** `choose()` loads an aircraft in a thread of its own while the one before keeps flying, and everything else (map, start, menus) works meanwhile. The newest choice wins: an older one is given up between two steps of `warmup_steps()`. Also the first aircraft is loaded this way, so the page opens at once.
- **Values that may change in flight.** `FDMSource` passes the `Law` of the active control setup and the battery drain to the compiled step as arguments. Another setup, a new constant or "endless battery" therefore works at once, without compiling.
- **Flight code.** A control setup of the kind *code* ([control/](../src/aircraftsim/control/flying.py)) gives the commands in place of the sticks. JAX controllers run inside the compiled frame; for Python and C++ `FDMSource` makes one physics step per call and asks their process in between. A block diagram is a JAX controller; if it has blocks outside JAX, `OutsideFlight` ([outside.py](../src/aircraftsim/sources/outside.py)) cuts the step where they are called. It is loaded with the aircraft and again on a reset after a change. `frame["code"]` = `{id, state, msg, load, debug}` ([signal channels](concepts/signal-channels.md)).
- **Crash detection.** After each frame, a `CrashDetector` (from [sim/crash.py](../src/aircraftsim/sim/crash.py), built from the source's `crash_limits`) judges the frame's `contact` report. It emits `touchdown` and `crash` events and sets `frame["crash"]`, which stays latched until the next reset. It is display only: nothing in the simulation reacts to it.
- **Gates.** A `GateDetector` (from [sim/gates.py](../src/aircraftsim/sim/gates.py), built from the world's gates) checks each frame's CG segment against the gates. A passage emits a `gate` event and updates `frame["gates"]` = `{passed, last}`, reset with the vehicle. Like the crash flag it only reports ([gates](concepts/gates.md)).
- **Races.** In a world with a course, a `RaceDetector` ([sim/race.py](../src/aircraftsim/sim/race.py)) turns passages and strikes into a run and sets `frame["race"]`. Its events replace the raw gate events. The session keeps 30 poses per second of the run, and a `RunStore` ([viz/runs.py](../src/aircraftsim/viz/runs.py)) writes it to `<log dir>/runs/` if it succeeds ([races](concepts/races.md)).
- **Start gate.** `spawns()` offers `gate` in addition to the source's own spawns if the aircraft fits through the course's start gate. Multirotors are also offered `floor`, on the ground behind that gate (`World.floor_start`), as their default. Choosing a world with a course selects the first one.
- **World.** The session holds one `World` ([sim/worlds.py](../src/aircraftsim/sim/worlds.py)), read from its [map file](concepts/maps.md) by [sim/maps.py](../src/aircraftsim/sim/maps.py). When the file was changed, the next reset takes the new version and sends a new `hello`. A `world` message switches it and resets the vehicle. An `ObstacleDetector` ([sim/obstacles.py](../src/aircraftsim/sim/obstacles.py)) compares the source's `body_points` with the obstacles, gate frames and, on such a map, the [landscape](concepts/worlds.md#5-landscapes) and hands a strike to the crash detector ([worlds](concepts/worlds.md)).
- **Recording.** A new `Recorder` starts on every reset, vehicle change or recording toggle; on a course at once in a run from `gate` or `floor`, otherwise when the start gate has been passed. It ends with a crash. The time of the start is in the meta data as `t0`. Logs with fewer than 3 frames are deleted. Saved logs are announced with an `event` message.
- **Threads.** `world` and `reset` messages can take a moment (trim, ground settling). The server runs them in a worker thread via `asyncio.to_thread`. `LiveSession._lock` guards the source and the recorder. Outgoing messages from other threads go through a thread-safe deque.

### 7.3 Sources (`sources/`)

A source implements the `SimSource` protocol: `info: VehicleInfo`, `reset(spawn, start=None) -> frame`, `step(control, frame_dt) -> frame`, `warmup()`, and optionally `warmup_steps()`: the same in parts, between which loading can be given up.

**`FDMSource`** wraps the JAX core for one vehicle:
- `n_sub = round(physics_hz / frame_hz)` physics steps per frame, at `dt = 1 / (frame_hz · n_sub)`. For example, 4 × 1/240 s for fixed-wing and 8 × 1/480 s for the quad. They run as one `jax.jit`-compiled `substeps` call per frame.
- **Spawn states** are computed in `warmup()` and cached:
  - *air*: trim at cruise for fixed-wing, hover for multirotors
  - *runway/ground*: placed on the gear and settled for 2 s, brakes on and disarmed
- The trim from the air spawn becomes a base trim, added to the pilot's trim, so the aircraft starts trimmed with centred sticks.
- Reset frames use a single non-advancing step (`_peek`) to report outputs at the exact spawn state.
  - *gate*: the *air* state moved to `start = (position, heading)`
  - *launch* (flying wing): trimmed at `launch_speed`, `launch_height`
- A fresh PRNG key is split off for every frame.
- Each frame carries a `contact` report: per-point peak impact speed over the frame's substeps, peak load factor, touched and on-ground flags.

**`JSBSimSource`** flies JSBSim's own c172p through the same pipeline, in a local flat-earth NED frame. It is for side-by-side comparison with our `c172p`. It builds the same `contact` report from JSBSim's gear properties (`WOW`, `compression-velocity-fps`, `forces/fbz-gear-lbs`) and uses the same crash limits as our c172p.

## 8. Viewer and wire protocol (`viz/`)

### 8.1 Messages ([viz/protocol.py](../src/aircraftsim/viz/protocol.py))

The browser and the server exchange JSON over one WebSocket, `/ws/live`.

| Direction | `type` | Payload |
|---|---|---|
| server → browser | `hello` | Vehicle list (with visuals, spawns, description and `stats`), current vehicle, spawn, `world` (obstacles, gates, flags, pilot position) and the list of `worlds`, recording flag, frame rate, `live` (false: recorded logs only) and `loading` (the aircraft on its way, or `null`). Before the first aircraft is ready, `info` is `null`. Sent on connect and after a vehicle or world change. If a vehicle can't be loaded, `failed` and `reason` say so. |
| server → browser | `frame` | A `StateFrame` (`t, vid, pos, quat, omega, vel_ned, airspeed, alpha, beta, altitude, height_agl, euler, controls, extra`) plus `failsafe`, `paused`, `hold`, `contact` (see 7.3), `crash` (`null` or `{t, reason, point, value, limit, msg}`) `gates` (`{passed, last}`) and `end` (`null`, or `{left, over}` after a crash or the finish: seconds until everything stands still, and whether it does). In a world with a course also `race` (`{clock, next, passed, splits, valid, standing, result, lap, laps, gate}`; the last three are `null` without laps, `gate` counts the gates of the lap). |
| server → browser | `event` | A status message (`reset ...`, `saved <log>` with `log_name`, `touchdown 1.2 m/s`, `CRASH: ...`, `gate 1 passed` with `gate`, `direction` and, in a race, `ok`; `run saved` with `run`) with a `kind`. |
| server → browser | `setups` | `aircraft`, `setups` (its control setups: `{id, title, kind, controller, ...}`) and `setup` (the one that flies), `displays` of its diagram (`{block, title, unit, decimals, names, rate, n}`, from top to bottom) and `board` (`{order, plots}`, as saved), after every change. `hello` has them as well. The values are in each frame, `code.show`: block → numbers, or null if something else flies. |
| server → browser | `loading` | `name`: this aircraft is being loaded. A `hello` follows when it is ready or has failed. |
| browser → server | `controls` | `ControlFrame`: `sticks, mode, trim, aux, seq`. Sent on every animation frame (~60 Hz), but only while flying. |
| browser → server | `reset` | `spawn` |
| browser → server | `vehicle` | `name`, optional `spawn` |
| browser → server | `world` | `name` |
| browser → server | `release` | – : the pilot lets go, HOLD at once (start screen, waiting for the start) |
| browser → server | `pause`, `record` | `value` (bool) |
| browser → server | `battery` | `endless` (bool): the charge stays where it is |
| browser → server | `setup` | `id`: this control setup flies from now on |
| browser → server | `hangar` | – : own aircraft were changed, send a new `hello` |

HTTP routes:
- `/` the viewer page; `/static/*` its assets. The page refers to them as `/static/v<version>/*`, where the version changes with every change of a file: a browser can never mix old modules from its cache with new ones
- `/api/logs` all recordings, newest first, with world, aircraft, duration, outcome and the reason of a crash (from the first and last line of each log); finished runs whose flight was not recorded are listed as `run/<file>`. Logs without a world count as the flat field. `/api/logs/{name}?max_points=3000` one of them, decimated, with `crash` = `{t, pos, msg}` if there was one
- `/api/trajectories?world=&vehicle=` everything a ghost or a line can show in a world: computed line, stored runs (fastest first), recent flights; `/api/trajectory?id=&world=&vehicle=` one of them
- `/api/status`
- `/api/setups/{aircraft}...` control setups of an aircraft: add, change, constants, default, load code again; `/api/code...` the files of flight code. All routes are listed at the top of [setups_api.py](../src/aircraftsim/viz/setups_api.py). Only files that are already in `controllers/`; the same header as below
- `POST /api/quit` ends the program (the button *Quit*): recordings are finished and computations stopped. If one is running, it only answers which, until it is called with `?sure=true`.
- `/api/maps...` map files: new, copy, open, the state of a file with its errors and hints, revert, delete; listed at the top of [maps_api.py](../src/aircraftsim/viz/maps_api.py)
- `/api/diagrams...`, `/api/blocks` block diagrams: the blocks there are, reading, checking and saving the diagram of a setup, whether it is differentiable, live values, templates for functions; listed at the top of [diagrams_api.py](../src/aircraftsim/viz/diagrams_api.py)
- `/api/hangar...`, `/api/parts...`, `/api/controllers...` the aircraft editor and the controller designer; all routes are listed at the top of [hangar_api.py](../src/aircraftsim/viz/hangar_api.py). Changes need a live session and the header `X-AircraftSim`, which pages of other sites can't send

`create_app(session=None)` serves a view-only app (`aircraftsim view`).

### 8.2 Frame conventions

[frames.py](../src/aircraftsim/frames.py) and its JS mirror [static/js/frames.js](../src/aircraftsim/viz/static/js/frames.js) are the only places where NED is mapped to three.js's Y-up frame: `three = C · ned`, with C = [[0,1,0],[0,0,−1],[−1,0,0]] (x = east, y = up, z = south). The same C maps FRD body coordinates into the mesh frame, so a body→NED quaternion `(w, v)` becomes `(C·v, w)` in three.js `(x, y, z, w)` order. Tests check axes, known attitudes and the conjugation identity.

### 8.3 Browser modules (`viz/static/js/`)

There is no build step: ES modules with an import map, and three.js vendored under `static/vendor/three/` so the viewer works offline.

| Module | Role |
|---|---|
| `app.js` | Entry point. Wires the link, input and views; holds the phase (`menu` → `ready` → `countdown` → `flying` ⇄ `paused`, which continues through `countdown`; `flying` → `over` 5 s after a crash or the finish; `controls` are sent only while flying); runs the main loop and draws the chosen HUD with the *effective* flight mode, the *on ground*, *CRASH* and race clock pills, the banner after a crash or the finish and the gate toast. A window that opens during a flight, or an unplugged transmitter, pauses it. Exposes `window.aircraftsim` for debugging. |
| `start.js` | `StartWindow`: the window shown in `ready` and `paused`; `ThrottleStart`: the throttle gesture (up through 50 %, back to 5 % or less); `ThrottleBar`: the gesture with its bar, also in the result window. |
| `keys.js` | `KeyMap`: which key does what, by physical key, shown in the pilot's keyboard layout; key response. One key or combination (`Ctrl+KeyR`) per function: giving it away leaves the old function without one. An assigned combination beats the browser's own; the others stay with the browser. Kept in localStorage. |
| `controls.js` | `ControlsWindow` with the pages *Keyboard* and *Controller*. Keys and sticks can be tried there without changing the flight. |
| `analyze.js` | `Analyze`: the page with recorded flights, filtered by map and aircraft; loads only what is ticked. "Select finished" ticks the races flown from start to finish. Also the small map on the start screen. |
| `menu.js`, `pictures.js` | The start screen (see below); still pictures of aircraft and maps, rendered once off-screen. |
| `settings.js` | `Settings`: HUD style and camera, kept in localStorage; fills the toolbar selectors and the settings window from one list. The two FPV displays are allowed only with the cameras that move with the aircraft (follow, cockpit); with the others the classic one is shown and the choice is kept. |
| `hud/classic.js` | `ClassicHud`: artificial horizon, clock-face compass with three-digit heading, speed and height on rolling number drums; `drawSticks`. |
| `hud/fpv.js` | `FpvHud`: green full-screen display in the style of a fighter, without darkening the picture, with horizon and compass points, pitch ladder, flight-path marker, speed dial, height tape, roll scale, next gate. It uses the camera's focal length, so it lies exactly on the scene in the cockpit camera. |
| `hud/light.js` | `LightHud`: the bright alternative to `FpvHud`: bank scale, moving speed and height tapes, pitch ladder on the scene, heading-up radar with course line, gates and distance, compass and throttle gauge, trim. |
| `world.js` | `WorldModel`: sky, ground, and the obstacles, flags, gates (frame coloured by role, filling that turns from red to green) and course line of the current world. As a `model` (review) it has no sky and no trees and can be see-through. |
| `race.js` | `Ghosts`: which ghost flies and which lines are drawn, kept in localStorage per world; the page to choose them; `ResultWindow` at the end of a flight, which the start key or the throttle gesture leaves for the next one. |
| `ghosts.js` | `GhostLayer`: the half-transparent aircraft, faded by its distance, and the trajectory lines. |
| `ws.js` | `Link`: WebSocket with auto-reconnect and pub/sub. |
| `gamepad.js` | `Input`: polls the Gamepad API (EdgeTX VID:PID 1209:4F54). Handles channel mapping, invert, deadband, expo and calibration (min/centre/max, which also fixes EdgeTX's centre asymmetry; switches use only the two ends). `learn()` finds the channel that the pilot moves and its direction. A control setup can have its own channels (`routes`, `setRoute`); what it doesn't name uses the common ones. Keyboard fallback. `throttle()`: the throttle keys also work with a transmitter; they take over from the stick's position until the stick is moved. Shortcut switches act when they are switched on. Settings live in localStorage. |
| `models.js`, `meshes.js` | `buildVehicle(visual)`: procedural meshes (fixed-wing, flying wing with dihedral, elevons, winglets and pusher prop, multirotor) authored in FRD and mapped once, and imported models with moving surfaces and propellers. Control surfaces that are only drawn on a wing come from the server, cut out as solids (`loadCut()`). |
| `editor/` | The aircraft editor: `editor.js` (the document, saving, undo), `panels.js` (the steps), `view.js` (3D view, moving and turning parts, what a camera sees), `sticks.js` (trying the controls), `wind.js` (the step *Wind tunnel*: mesh, points, results), `experiments.js` (the table of points), `tunnel.js` (map of the points, convergence, single tests), `grid.js` (mesh settings, the mesh in 3D with planes to drag), `flow.js` (pressure, cuts and streamlines in 3D), `forms.js`, `icons.js`, `chart.js`. |
| `setups.js` | `SetupsPanel`: the control setups of an aircraft, in the editor's step *Controls* and as the small panel *Constants* in flight; `CodeWatch`: the curves of `/debug`. |
| `maps.js` | The page for a map file: asks for its state five times a second, shows the last valid version, errors with their lines, and the line of what is clicked. |
| `diagram.js`, `lines.js` | The canvas for block diagrams. LiteGraph (`vendor/litegraph/`, loaded on first use) draws and moves the blocks; `Lines` draws the lines and moves their handles; connectors and problems come from the server. |
| `board.js` | `Board`: the displays of the flying diagram at the left edge, with order and curves. |
| `figures.js` | The key figures of an aircraft and which of them its type shows. |
| `sorting.js` | `grip()`: sorts the rows of a list by mouse or arrow keys. |
| `shapes.js` | The shapes of components, the same in the editor and in flight. |
| `controllers.js` | The designer for hover controllers with curves, for one setup or for shared values. |
| `api.js` | Requests to the editor's routes. |
| `store.js` | `TrajStore`: the loaded logs and the time scrubber, shared by the Cube and Top views. |
| `views/live.js` | `LiveView`: the world, vehicle, trail, shadow dot below the CG and the cameras: follow, ground pilot, cockpit, orbit, and the slow turn on the start screen. Follow and cockpit use the cameras placed in the editor, if there are any. The ground pilot zooms in up to 5× to keep the aircraft at 1/20 of the screen width or more. The ground and runway are drawn as non-depth-writing layers with a logarithmic depth buffer, which avoids z-fighting. |
| `views/land.js`, `landscape/` | `Land`: draws the landscape of a map on a canvas of its own, with fewer pixels when the graphics card can't follow. `landscape/` is a copy of the map loader's renderer: change it there (tested). Files come from `GET /landscapes/<name>/<file>`; `world.landscape` is `null` or `{name, revision, lift}`. |
| `views/motion.js` | `Motion`, `Smooth`: the aircraft is drawn between received frames, about 25 ms behind, and the camera's position relative to it is low-passed. Both together keep the picture steady when frames arrive unevenly. |
| `views/cube.js` | `CubeView`: all trajectories in their bounding box inside the half-transparent map (slider "3D map"), crashes, the aircraft scaled so that their largest dimension along x, y or z is the same share of the box (slider "Aircraft size"), OrbitControls, time scrubber. |
| `views/topview.js` | `TopView`: 2D north-up tracks, metric grid, scale bar, start, end and crash markers, obstacles, gates, course line, aircraft as triangles of the same share of the map. |

The tabs are **Menu** (the start screen) and **Fly**. The Analyze page opens from the start screen; `aircraftsim view` shows only that page.

**Start screen.** Four cards span the width:
1. *Aircraft*: picture in front of a hangar ([source](../src/aircraftsim/viz/static/img/SOURCES.md)) and key figures; while an aircraft is being loaded, a note covers the picture here and on the page with all aircraft. Another one, or another map, can be chosen meanwhile. Opens a page with all aircraft in one list, and the buttons to create, change, copy and delete them (*Reset* for a changed one that comes with the program) and to set their controls.
2. *Map*: picture and description. Opens a page with the worlds and the start (start gate, in the air, runway, hand launch, on the ground).
3. *Fly*: the chosen aircraft at its start position in the chosen world. A click opens the flight view and resets the vehicle. The simulation stays on HOLD at t = 0 until the pilot starts the 3 s countdown (see [races, section 2](concepts/races.md#2-the-start)).
4. *Analyze*: the latest flights on the chosen map from above. Opens the Analyze page: 3D cube and top view side by side or alone, a menu for the map, a menu with checkboxes for the aircraft, and the trajectories grouped by aircraft.

*Ghost and lines* below the cards opens the page for choosing them, *Controls* the window for keys and transmitter.

Going back to the menu parks the vehicle at its start again. HUD style and camera are set in the settings window (from the start screen or the toolbar) or directly in the toolbar while flying.

### 8.4 Logs ([viz/recorder.py](../src/aircraftsim/viz/recorder.py))

| Format | Written by | Contents |
|---|---|---|
| `.jsonl.gz` | `Recorder` (live flights) | First line `{"meta": {...}}`, then one `StateFrame` per line, decimated to 30 Hz. Lines with `"signal"` hold what a display of a block diagram showed while its curve was on: first one with `title, unit, names, rate, size`, then ones with `t` and `x`, about every half second; `load_signals()` reads them, everything else skips them. Numbers have nine digits, which gives back every single-precision value exactly; times of races have all of them. Compressed while flying and written once a second, so a killed session still leaves a readable log; what is cut off at the end is tolerated. `meta.world` and `meta.info` hold name, title and `version`: the content is in `maps/<version>.json.gz` and `aircraft/<version>.json.gz` beside the logs, `load_log()` puts it in, `tidy()` deletes unused ones ([why](concepts/races.md#4-stored-runs)). Plain `.jsonl` files from before 2026-12-30 have everything inside and still load. |
| `.npz` | `write_batch()` (scripts, future RL evaluation) | `t (T,)`, `pos (E,T,3)`, optional `quat (E,T,4)`, a JSON `meta` string, extra arrays. |

Neither format needs the server. A headless machine writes files, and `aircraftsim view <dir>` (or an SSH tunnel) shows them later.

## 9. Tests (`tests/`)

`uv run pytest` takes 20 to 30 minutes on a laptop CPU (325 test cases), less if started as two or three processes with a part of the files each. `conftest.py` sets `JAX_PLATFORMS=cpu` unless it is overridden. The `x64` fixture runs a test in float64.

| File | Covers |
|---|---|
| `test_smooth_interp.py` | Finite gradients of the `safe_*` functions at 0, `soft_clip` shape, interpolation (knots, clamping, N-D), quaternion/Euler/DCM round trips. |
| `test_rigid_body.py` | Free fall; torque-free rotation conserves energy and angular momentum. |
| `test_fixed_wing.py` | Aerosonde: trim converges and holds altitude, control response signs, stabilised mode levels the wings, `check_grads` with respect to state, params and controls, NaN-free gradients at edge states, `vmap` over 4096 envs, BPTT gradient matches finite differences. |
| `test_multirotor.py` | Quad: hover in both modes, Acro rate tracking and signs, Angle mode reaches the tilt without oscillation, recovers from inverted, airmode at full throttle, resting on the ground, arming and takeoff, `check_grads`, edge-state NaN checks, `vmap`. |
| `test_c172p.py` | Against JSBSim: shipped spec equals a fresh import, inertia equals a point-mass build-up, aero forces and moments over 25 states, trim at 4 conditions, elevator and aileron doublet responses. Also `check_grads`, edge-state NaN checks, stall-hysteresis switching. |
| `test_flying_wing.py` | Flying wing: spec signs, mass, inertia and battery position, the model reproduces the CFD lift, moment and drag polar, hands-off trim at 14 m/s (holds 20 s), elevon mixing signs and per-surface saturation, ground-effect factors (both `LinearAero` aircraft: limits, finite gradients at h ≤ 0, `k_ge = 0`), hand-launch climb-out, `check_grads`, edge-state NaN checks, `vmap`. |
| `test_crash.py` | Crash detector logic (touchdown, latching, each criterion); drops from the JAX core (gentle → touchdown with sink = free-fall speed, hard → hard landing, inverted quad → structure strike); peaks don't change the dynamics; JSBSim reference reports a hard landing; sink limit governs before the load backstop for every aircraft, fuselage level and all gear together. |
| `test_gates.py` | Gate crossing geometry (inside, beside, above, short, wrong way, very fast, rotated gate), detector counts, flight order and reset, LiveSession hello / frame / event, the trimmed Aerosonde flies through a gate ahead of it. |
| `test_maps.py` | Map files: every kind of object and rule, errors with their lines, the schema, kept versions and reverts, half-written files, hints, routes, a change during a flight, the examples of the guide; the fingerprints of the shipped courses. |
| `test_worlds.py` | Box and cylinder tests (inside, beside, above, rotated, very fast), a pole hitting the wing between two contact points, gate frame vs opening, the building's door and windows, spawns clear of obstacles, coast and valley no harder than the canyon, crash latch, LiveSession strike, world switch and release. |
| `test_landscape.py` | Maps in real terrain: heights with fine tiles, strikes with ground, trees and houses, errors in the map, start and height above the terrain in a flight, the renderer equals that of the map loader (skipped if it isn't next to this folder). |
| `test_ground_friction.py` | Aerosonde and C172P take off at full throttle and come to rest without a brake; wheels use the grass coefficient. |
| `test_power.py` | Battery (charge balance, sag, cut-off, endless), motors and propellers against their formulas and measured points, motor lag; simple thrust linear in the throttle. |
| `test_assembled.py` | Tables over α and β: exact at the nodes, continuous slope, symmetric; any attitude and standstill; gradients through a flight with and without battery; same aircraft as with `LinearAero`-style tables. |
| `test_hangar.py`, `test_hangar_flight.py` | STL files (binary, ASCII, damaged), bodies, units, axes; volume and inertia against formulas; weights from materials; turned parts; lights and cameras; hinge lines; propeller data offline; what counts for weight and airflow, propeller beside its motor, older files, own ballast; which components stick out, twins alike, the tunnel view is what the mesher gets. The built-in flying wing as STL: estimate against the built-in numbers, and it flies; zero-points worked out and as own angles; a simple thrust unit; a rebuilt quad flies like `quad_x250`. |
| `test_hangar_api.py` | The editor's routes from the uploaded files to a finished aircraft, limits, rights, view-only server; controller designs. |
| `test_airframe.py` | The model for all aircraft of the editor, on the winged quad and the tiltrotor: hover, response signs, transition and back, trimmed wing flight, tilting motors, thrust in a climb, flight code levels, `check_grads`, edge-state NaN checks, `vmap`. |
| `test_setups.py` | Control setups: older files, copies, the table, changing in flight without compiling, the viewer's routes. |
| `test_displays.py` | Displays: what the board gets, every physics step, settings without compiling, programs outside, limits, rates and sizes in the log, a flight with the live session. |
| `test_diagram.py` | Block diagrams: every block, noise and delay of the sensors, functions in three languages, loops and sizes, ready-made ones fly like the setups they show, constants without compiling, failures, training, the mark *differentiable*, routes. |
| `test_controllers.py` | Controller designs as files; margins and damping against formulas *and* against flights just below and above the limit; suggested values for motor lags of 20–100 ms; new gains in flight without compiling. |
| `test_ranges.py` | Laminar drag correction, limits of stall and drag and their sources, *Fly as*, random aircraft under `vmap` and `grad`. |
| `test_tunnel.py` | Wind-tunnel sweep with a made-up solver (stop, resume, failed and unsettled points, several points at once), the fit recovers a known aircraft; single tests, pictures of the flow, when a point counts as finished; OpenFOAM itself on a block, if it is installed, also starting from a scaled flow. |
| `test_experiments.py` | Order of the points and what each starts from, below and beyond the stall; points left out; flows are kept only while they are needed; the change with the speed; scaled fields; streamlines in pairs. |
| `test_solids.py` | Drawn control surfaces: closed from −30° to +30°, volume, flat ends, gap, fins; models that can't be cut. |
| `test_shipped.py` | The shipped aircraft: published values come out, all fast modes damped, take-off; a change makes a version in the hangar, deleting it brings the original back. |
| `test_editable.py` | The aircraft that exist in Python too: weight, inertia, trim and response to the sticks as there, at rest on the ground; the quads' thrust, motors and drag. |
| `test_control.py` | Flight code: channels and levels, signs, gradients and `vmap`, the same flight live and in training, C++ = Python = JAX, errors, time limits and takeover, the examples, files and routes, nearest obstacle and course point. |
| `test_guide.py` | The code printed in [Writing controllers](writing-controllers.md) flies and trains; the ArduPilot installer. |
| `test_sitl.py` | The ArduPilot bridge with a simulated client: packets, motor order, lost and repeated packets, flight; aircraft that hover and glide as QuadPlanes. |
| `test_docs.py` | Every relative link, image and `#anchor` in `README.md` and `docs/` resolves. |
| `test_races.py` | Floor start (clear, dry, free way to the gate, ranked separately). Race rules (order, early, missed, wrong way, strikes, practice, splits and best), every course flown by the computed line of its aircraft without a strike, run store and API, the list of recordings with map, aircraft and outcome, a LiveSession race from start gate to stored run. |
| `test_viewer.py` | Frame conventions, recorder round trips (including files cut off, older ones, kept maps and aircraft, and `.npz`), LiveSession HOLD and failsafe with a fake clock, reset, pause and recording, WebSocket and log API, view-only server. |

## 10. Not built yet

These are placeholders in the layout. The design leaves room for them, and nothing written so far needs to change to add them. Most of them follow from the lessons of the thesis.

- **`aircraft/rc_trainer.py`**: `TableAero` tables generated offline by `tools/gen_rc_trainer_aero.py` (AeroSandbox, `tools` extra).
- **`fdm/sensors.py`, `fdm/delays.py`, `fdm/perturbations.py`** (next, also for flight code and its training):
  - noisy, keyed measurements kept separate from the true state
  - measurement and actuation delay ring buffers
  - test-time wind, gusts, payload and actuator faults
- **`sim/`**:
  - truncated BPTT on top of `control.loop.rollout`, with a random cut phase, per-episode gradient norms
  - `distributions.py`: parameter distributions for plant classes and domain randomisation
  - `costs.py`
- **`envs/`**: a functional (Gymnax-style) env, history windows for in-context policies, and a Gymnasium adapter.
- **Verification and benchmarks**: the rigid body against MuJoCo (dev dependency already present), and a CPU vs GPU `vmap` throughput benchmark.
