# Ground contact and crashes

Code: [ground.py](../../src/aircraftsim/fdm/ground.py) (contact physics, part of the differentiable core), [sim/crash.py](../../src/aircraftsim/sim/crash.py) (crash detection, outside the core), the `crash` fields in [aircraft/](../../src/aircraftsim/aircraft/).

## 1. Contact model

Every vehicle has a set of **contact points** in body axes:
- the gear: wheels, belly skids or landing pads
- **structure points**: wing tips, nose, canopy, tail, the top of the quad frame, which tell us when something other than the gear touches

Each point is a spring–damper along the ground normal, with friction in the ground plane. The structure follows JSBSim's `FGLGear`, made smooth so that gradients exist through touchdown (design rule 4: no impulses, no events).

```
penetration    d = z_point − z_ground                         (> 0 below ground)
normal force   N = softplus( k · softplus(d) + c · gate(d) · ż ) · gate(d)
               gate(d) = sigmoid(d / d_s)                     (switches the damper on at contact)
friction       F_x = −μ_x N · v_x / √(v_x² + ε²)               (rolling direction: μ_roll + μ_brake · brake)
               F_y = −μ_lat N · v_y / √(v_y² + ε²)             (sideways)
```

- The outer `softplus` keeps **N ≥ 0**: the ground pushes but never pulls, even while the damper term is negative (extending).
- Stiffness comes from a target static deflection: `k = load share · m g / δ_static`. Damping is `c = 2ζ√(k m_eff)` with ζ = 0.7 by default.

  | Aircraft | δ_static |
  |---|---|
  | Aerosonde | 2 cm |
  | Flying wing | 8 mm |
  | Quad | 4 mm |
  | C172P | JSBSim's spring and damper coefficients |

- Smoothing scales are `d_s` = 5 % of δ_static for the penetration, 1 % of the weight for the force, and `ε` = 0.05 m/s for the friction.
- The nose wheel steers with the yaw stick (`steer_gain`). Brakes (`aux[0]`) add `μ_brake` on the main wheels.

**Rolling friction.** An RC transmitter usually has no brake channel, so an aircraft must come to rest on rolling friction alone. The field is therefore grass: all wheels use `MU_ROLL_GRASS` = 0.10, the upper end of the usual range for grass (tyres on pavement have 0.02–0.03).

| Aircraft | μ_roll | Stop without brake, throttle at idle | Takeoff run |
|---|---|---|---|
| Aerosonde (wheels) | 0.10 | 14 s from 17 m/s | 33 m to 17 m/s |
| C172P (wheels) | 0.10 | 35 s from 28 m/s | 349 m to 28 m/s |
| Flying wing (foam belly) | 0.35 | 3 s from 9 m/s | hand launch |
| Quad (pads) | 0.6 | — | — |

- JSBSim's own C172P has 0.02. The data file keeps that value, and only our contact model replaces it.
- The C172P's engine still gives about 100 N at idle. That is why it takes longer to stop than its speed alone suggests.

![Normal force, friction and a drop](../../media/contact_model.png)

**Slopes.** The ground is a piece of terrain, `Environment.terrain` ([terrain.py](../../src/aircraftsim/fdm/terrain.py)): a square grid of heights with a place and a spacing. Between its points the height follows a Catmull-Rom surface, whose slope has no jumps. Every contact point touches the plane that lies on the ground below it:

- with the height `h` of the point over the ground and the unit normal `n`, the penetration is `−h · cos γ`, and the damper takes the speed along `n`;
- the normal force acts along `n`, rolling and lateral friction act in the plane, in the directions of the wheel;
- the plane is exact for an even slope. An edge sharper than the distance of the grid points is rounded, and a wall counts as a steep slope.

Flat ground is the same code with equal heights. The grid is data like the wind, so another piece of ground never compiles the step again, and gradients with respect to heights exist. For a [landscape](maps.md#7-landscapes) the game passes 64 × 64 points at 0.5 m around the aircraft and moves this window along, without changing any height in it.

**Smooth Coulomb friction** has no stiction. Below about ε, friction is viscous rather than static. An aircraft with some thrust therefore creeps instead of standing perfectly still, which is the price of differentiability. The creep speed is about ε · T / (μ_x N): a few mm/s for the C172P at idle. On level ground nothing else creeps. On a slope of angle γ everything creeps downhill, at about ε · tan γ / μ for standing legs; wheels with μ = 0.10 begin to roll at 6°, as real ones do on grass.

**Not modelled:**
- tyre slip curves (Pacejka), and rolling resistance that varies with speed
- oleo or air-spring strut non-linearity; the strut is a linear spring and a linear damper
- obstacles that push back: trees, houses and wires are detected, and the aircraft passes through them ([worlds](worlds.md#2-obstacles))

## 2. The crash flag

The crash flag never feeds back into the physics: the aircraft flies, slides or falls on as if nothing had happened. But **a crash ends the flight**, 3 s of simulated time later ([the end of a flight](#the-end-of-a-flight)). It appears as a red **CRASH** banner with its reason (e.g. *"hard landing: left main wheel 3.4 m/s sink"*), latched until reset (Ctrl + R). There is also an *on ground* pill. Touchdowns appear as small toasts with their sink rate. Damage is deliberately not modelled yet.

### The end of a flight

The first **crash**, or the **finish** of a [race course](races.md) (successful or failed), starts a timer of 3 s of simulated time. A pause stops it.

1. During the 3 s the aircraft still follows the sticks and the recording goes on. A banner shows the reason and the seconds left. **After a crash** the view changes to a spectator who looks at the aircraft from outside, from the side it came from and then slowly around it, whatever camera was chosen. Instruments, displays and status pills disappear. Both come back with the reset. After a finish without a crash camera and instruments stay.
2. Then the simulation and the recording stop. The last picture stays, with a window above it: the reason of the crash or the result of the race, and the buttons **Reset** and **Menu**.
3. The start key (**Enter**) or the [throttle gesture](races.md#2-the-start) flies again: back to the start position, then the 3 s countdown. The gesture has to begin after the window has opened. A reset (Ctrl + R) does what it does in flight: on a course the aircraft waits in the start gate, anywhere else it flies again at once.

This holds in every world, with and without a course.

After a **successful** finish crashes are ignored: no flag, no message, nothing in the log. After a failed finish they are still reported.

In the log every frame from the crash on carries its time, place and reason. The Analyze page marks the place with a red cross, names the reason and draws the rest of the track faintly.

How it is computed, without touching the physics:
1. The core only *reports* per-point penetration and vertical speed (`contact_depth`, `contact_vn`). They are diagnostics and are never fed back. A test checks that the dynamics are bit-identical whether or not anyone watches.
2. A physics frame has several substeps, e.g. 4 at 240 Hz for a 60 Hz frame. `substeps(..., peaks=contact_peaks)` keeps the **maximum over the substeps**, so a 2 ms touchdown spike is never missed.
3. [`CrashDetector`](../../src/aircraftsim/sim/crash.py) (plain Python, in the live app) judges each frame's report against the aircraft's `CrashLimits`:

| Check | Fires when | Reason |
|---|---|---|
| Gear sink rate | a **gear** point touches with vertical speed > `vn_gear` | `hard_landing` |
| Structure strike | a **structure** point touches with vertical speed > `vn_structure` | `structure_strike` |
| Load backstop | total contact load / weight > `load_factor` | `overload` |
| Obstacle strike | any part touches a building, a pole or a gate frame, at any speed ([worlds](worlds.md#3-strike-detection)) | `obstacle_strike` |

| Aircraft | `vn_gear` | `vn_structure` | `load_factor` |
|---|---|---|---|
| Aerosonde | 2.0 m/s | 1.0 m/s | 9 |
| Flying wing (belly skids) | 2.0 m/s | 1.5 m/s | 12 |
| Quad 250 (all three presets) | 3.0 m/s | 1.5 m/s | 36 |
| C172P | 3.0 m/s | 1.0 m/s | 21 |

A touchdown is reported after at least 0.5 s in the air, so bounces and taxiing don't spam events.

## 3. Why sink rate first, load factor second

The question was whether to limit the **speed perpendicular to the ground** or the **force relative to the weight**. We use both, with sink rate as the primary criterion:

1. **Sink rate doesn't depend on the contact model; force does.** The touchdown speed is kinematics: whatever the gear, the aircraft arrives at it with the speed it had. The peak force depends on stiffness, damping and attitude, and our contact is a smooth penalty model tuned for differentiability and integrator stability, not a calibrated landing gear. With a linear damper the force jumps to `c · v` at first contact, so **peak load ∝ sink rate**, with a slope that is a model parameter.

   ![Drop tests: peak load vs sink rate](../../media/drop_test.png)

   The C172 uses JSBSim's damping of 1600 lbf/(ft/s) per main wheel. It reaches 16.5 g at 3 m/s when all three wheels hit together, and 13.8 g with the fuselage level, nose wheel first. A real C172 sees around 3 g at its limit sink rate: an oleo or spring-steel gear in series with a tyre builds force up gradually. The force criterion would therefore have to be re-tuned for every contact parameter change. The sink criterion would not.

2. **Sink rate is what the regulations specify.** Gear is designed for a *limit descent velocity*:
   - 14 CFR 23.473(d): `V = 4.4 (W/S)^¼` ft/s, at least 7 and at most 10 ft/s. That is 8.5 ft/s = 2.6 m/s for the C172 (W/S ≈ 14 lb/ft²).
   - 14 CFR 25.473: 10 ft/s = 3.05 m/s for transport aircraft.
   - The reserve-energy drop test (23.727) uses 1.44× the limit drop height, i.e. 1.2× the sink rate. Our `vn_gear` = 3.0 m/s for the C172 lies between the limit and the reserve value.
3. **A pilot can read it.** The variometer shows sink rate, and the touchdown toast reports it.
4. **Per point, it tells gear from structure apart.** A wing tip touching at 1 m/s is a crash even though the load is small.

The **load backstop** catches what a per-point check misses: several points loading at once, a bounce that compounds, or a hard nose-and-mains impact at moderate per-point sinks. It is set to about **1.5× the peak load of a drop at `vn_gear`, in the worst attitude**. That keeps the two criteria consistent: below `vn_gear` the backstop never fires first. `test_sink_rate_governs_gear_touchdowns` checks this for every aircraft, both with the fuselage level and with all gear touching together.

**Possible extensions**, to be decided before crashes get consequences:
- in-flight **over-stress**: the aerodynamic load factor `n_z` above the structural limit, e.g. +3.8 g for a normal-category aircraft (14 CFR 23.337). This is unrelated to the ground;
- **side load** on the gear (landing in a crab) and **sliding speed** of structure points (belly landing on concrete vs grass);
- calibrated gear models (a stiffer tyre in series with a softer strut) if realistic g values are wanted.

## Status

| Concept | Code today | Target / open |
|---|---|---|
| Smooth spring–damper contact, smooth Coulomb friction, brakes, steering | done | — |
| Rolling friction of a grass field, stops without a brake | done (`MU_ROLL_GRASS`, test) | one surface everywhere; friction per surface (runway, grass) with richer worlds |
| Per-point depth and vertical speed as diagnostics, peaks over substeps | done | — |
| Crash flag: sink per gear point, structure strike, load backstop, latched, display only | done (`sim/crash.py`, banner and pills in the viewer) | damage: **open** (later) |
| The flight ends 3 s after a crash or the finish | done (`app/live.py`, tested; window in the viewer) | — |
| Spectator's camera without instruments after a crash | done (`views/live.js`) | keeping clear of trees and houses |
| Limits consistent with drop tests in both attitudes | done (test) | re-check whenever contact parameters change |
| In-flight over-stress, gear side load, sliding speed | not built | see extensions above |
| Calibrated, non-linear gear | not built | only if realistic g readings are wanted |
