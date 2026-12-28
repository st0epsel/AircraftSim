# JSBSim

[JSBSim](https://github.com/JSBSim-Team/jsbsim) is an open-source (LGPL-2.1), data-driven 6-DOF flight-dynamics library in C++. It is the FDM behind FlightGear and is used widely in research. We use version 1.3 from pip in two ways:
- as the **source of the Cessna 172P model**, whose aerodynamics, mass, gear and propeller we import into our differentiable core;
- as a **non-differentiable reference oracle**, flown side by side as `jsbsim_c172p` and used in the tests.

It is never part of the training graph.

## 1. What JSBSim does

An aircraft is a set of XML files:

| Section | Contents |
|---|---|
| `<metrics>` | wing area, span, chord, reference points |
| `<mass_balance>` | empty weight, CG, inertia, point masses |
| `<ground_reactions>` | contact points with spring, damper and friction coefficients |
| `<propulsion>` | engines (piston, turbine, electric, rocket) and thrusters (propellers with C_T and C_P tables) |
| `<flight_control>` / `<system>` | the FCS as a block diagram: gains, filters, switches, actuators |
| `<aerodynamics>` | one **function tree** per force and moment axis (DRAG, SIDE, LIFT, ROLL, PITCH, YAW); each tree sums products of `q̄ S`, coefficients, tables over α, β, δ, h/b, ... |

Everything talks through a global **property tree** (`aero/alpha-rad`, `fcs/elevator-pos-rad`, ...), which is also its scripting and I/O interface.

**One time step** (default `dt` = 1/120 s). `FGFDMExec::Run()` calls its models in this fixed order:

```
Propagate → Input → Inertial → Atmosphere → Winds → Systems (FCS) → MassBalance → Auxiliary
→ Propulsion → Aerodynamics → GroundReactions → ExternalReactions → BuoyantForces
→ Aircraft (sum of forces) → Accelerations → Output
```

- **Propagate runs first.** It integrates the state with the accelerations computed in the *previous* frame. The rest of the frame then computes air data, forces and accelerations at the new state, ready for the next frame.
- **Default integrators** (FGPropagate, verified in 1.3.3):
  - rotational rate: rectangular **Euler**
  - translational rate: **Adams–Bashforth 2**
  - attitude: **Euler**
  - position: **Adams–Bashforth 3**

  These are multistep methods: they reuse the derivatives of earlier frames instead of evaluating the model several times per step. They are cheap, but low order, and they need a start-up history.
- **Earth model.** JSBSim integrates in an Earth-centred inertial frame, on a rotating WGS-84 ellipsoid with J2 gravity. Our core uses a flat, non-rotating NED frame. `JSBSimSource` converts JSBSim's geodetic position to a local flat NED frame around the start point. For a few km of flying the difference is negligible.

## 2. Units: can JSBSim run in SI?

**No.** Internally JSBSim works in English units: ft, slug, lbf, s, rad, and °R for temperature. That is built into its C++ classes and into the property names, which carry the unit as a suffix: `-ft`, `-fps`, `-lbs`, `-psf`, `-slugs_ft3`. There is no global switch.

What *is* possible:
- **XML input in SI.** Most elements accept a `unit` attribute (`unit="M"`, `"KG"`, `"N"`, `"M2"`, `"KG*M2"`, ...) and are converted to English units when the file is loaded.
- **A few SI properties** exist for convenience, e.g. `position/h-sl-meters`.

So the SI question is answered at the **boundary**, which is what we do. Everything that leaves JSBSim is converted once, with exact factors (1 ft = 0.3048 m, 1 lbf = 4.448 N, ...). Inside our core everything is SI. The one exception: our `JSBSimAero` evaluates the imported function trees in English units internally and converts the result. The trees reference JSBSim's English properties (e.g. `q̄ [psf] · S [ft²] · C → lbf`), and rewriting each tree in SI would gain nothing: the coefficients are dimensionless and the conversion is an exact scale factor. `test_c172p.py` checks that our forces and moments match JSBSim's to 10⁻³ · q̄S over 25 random states.

## 3. How we use it

```
JSBSim pip package: aircraft/c172p/*.xml, engine/*.xml
   │  importers/jsbsim.py   function trees + tables, metrics, gear, prop tables, FCS limits;
   │                        mass, CG and inertia read from a running JSBSim instance
   ▼
aircraft/data/c172p.json    SI and FRD body axes about the CG (aero trees stay English)
   │  aircraft/c172p.py     JSBSimAero + PistonPropulsion + contacts + gains
   ▼
our c172p (differentiable)        vs.        jsbsim_c172p (JSBSimSource, the real thing)
```

**What is the same:**
- aerodynamics, including ground effect (`kCLge`, `kCDge`) and stall hysteresis
- mass, CG and inertia
- gear points, springs and dampers
- the propeller's C_T and C_P tables
- surface limits

**What differs, and why:**

| | JSBSim | Ours | Reason |
|---|---|---|---|
| Engine | `FGPiston` (manifold pressure, mixture, volumetric efficiency) | `PistonPropulsion`: torque/power-limited model fitted to JSBSim | smooth and simple; the mixture is not a training variable |
| Integration | Euler / AB2 / AB3 at 120 Hz | RK4 at 240 Hz | [integration.md](integration.md) |
| Stall-hysteresis flag | hard switch | smooth bistable state | differentiability |
| α̇ | from the body accelerations of the previous frame, `(u ẇ − w u̇)/(u² + w²)` | washout filter state | keeps the RK4 step explicit (α̇ would need the derivative being computed) |
| Ground friction | FGLGear static/dynamic friction, wheel-slip model | smooth Coulomb; wheels roll with μ 0.10 (grass) instead of 0.02 | differentiability; the aircraft must stop without a brake |
| Earth | rotating WGS-84 | flat NED | adequate for local flight |

**Tests against JSBSim** ([tests/test_c172p.py](../../tests/test_c172p.py)):
- the shipped spec equals a fresh import
- inertia
- aero forces and moments at 25 random states
- trim at four speed/altitude conditions
- elevator and aileron doublet responses
- a JSBSim drop test reporting a hard landing ([test_crash.py](../../tests/test_crash.py))

## Status

| Concept | Code today | Target / open |
|---|---|---|
| Importer for the c172p function-tree subset | done (product, sum, difference, quotient, abs, sin, cos, pow, max, min, value, property, 1–3-D tables) | other JSBSim aircraft may need more ops (e.g. `lt`/`gt`, `switch`) |
| JSBSim as live reference source | done (`jsbsim_c172p`) with crash detection | — |
| SI at every interface | done | — |
