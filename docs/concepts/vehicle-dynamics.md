# Vehicle dynamics

Every vehicle, from the 0.6 kg quad to the 850 kg Cessna, is one rigid body with six degrees of freedom. The vehicle models differ only in how they compute the forces and moments acting on that body. This page covers the shared part: frames, equations of motion, what happens in one time step, and the dynamic modes that come out of it.

Code: [rigid_body.py](../../src/aircraftsim/fdm/rigid_body.py), [vehicle.py](../../src/aircraftsim/fdm/vehicle.py), [fixed_wing.py](../../src/aircraftsim/fdm/models/fixed_wing.py), [multirotor.py](../../src/aircraftsim/fdm/models/multirotor.py), [actuators.py](../../src/aircraftsim/fdm/actuators.py).

## 1. Frames and air data

![Body axes, angle of attack and sideslip](../../media/frames_alpha_beta.png)

- **World: NED**, flat and non-rotating, with the ground given by `env.terrain` (level at z = 0 by default, [slopes](ground-contact-and-crashes.md#1-contact-model)). A flat earth is accurate to a fraction of a percent over the few kilometres and the speeds we fly. Earth rotation (Coriolis, ~7·10⁻⁵ rad/s) is far below any force we model.
- **Body: FRD** (x forward, y right wing, z down), with its origin at the centre of gravity.
- **Attitude:** the unit quaternion `q = [w, x, y, z]` rotates body to NED. Euler angles are only *outputs* (HUD, controllers). The state never contains them, so there is no gimbal lock at θ = ±90° (rule 5 in the outline).
- **Air data** ([`air_data()`](../../src/aircraftsim/fdm/vehicle.py)). The relative wind is `v_rel = v_body − Rᵀ(wind_ned + gust)`. From it:

  | Quantity | Definition |
  |---|---|
  | airspeed | `V = |v_rel|` |
  | angle of attack | `α = atan2(w, u)` |
  | sideslip | `β = atan2(v, √(u² + w²))` |
  | dynamic pressure | `q̄ = ½ ρ V²` |
  | Mach | `V / a` |
  | heights | MSL altitude and height above ground |

  The `atan2`s are NaN-safe, so gradients stay finite at V = 0. Non-dimensional rates such as `p̂ = p b / (2V)` use `√(V² + 0.25)` in place of `V`, so a hovering or parked aircraft doesn't divide by zero.

## 2. Equations of motion

Newton–Euler in body axes. Forces F and moments M are about the CG, in body axes; gravity is added separately ([rigid_body.py](../../src/aircraftsim/fdm/rigid_body.py)):

```
ṗ = R(q) v                       position, NED
v̇ = F/m + R(q)ᵀ g e_z − ω × v    body velocity (the ω × v term: the body frame rotates)
q̇ = ½ q ⊗ (0, ω)                 attitude
ω̇ = J⁻¹ (M − ω × J ω)            body rates (J full 3×3, products of inertia included)
```

After every step the quaternion is renormalised.

- Mass and inertia are constant: no fuel burn and no moving payload.
- The airframe is rigid: no aeroelasticity and no structural modes.

Each of these is a parameter we could randomise (CG shift, inertia ±x %) without changing the equations.

## 3. One time step

![Data flow of one physics step](../../media/step_dataflow.png)

`step(vehicle, env, state, cmd, key, dt)`:

1. **Controller, once per step (zero-order hold).** `controller()` maps the normalised command (sticks, mode, trim, aux) to actuator commands. The multirotor rate and angle loops and the fixed-wing stabilised mode run here, at the physics rate (240 Hz fixed-wing, 480 Hz quad), like a flight controller running at a fixed loop rate.
2. **Turbulence, once per step.** The gust state is advanced with the key and held for the step ([turbulence page](atmosphere-and-turbulence.md)).
3. **Dynamics, at each of the four RK4 stages.** `dynamics()` computes:
   - air data at the stage's state;
   - **actuators**: each surface follows its command with a first-order lag and a smooth rate limit, `ẋ = r_max · tanh((x_cmd − x) / (τ r_max))`. That is the linear lag for small errors and saturates at ±r_max for large ones. Rotor speeds use a plain first-order lag;
   - **propulsion**: thrust and torque at the current propeller or rotor speed, and that speed's own derivative ([rotors page](rotors-and-propellers.md));
   - **aerodynamics**: coefficient build-up → wind-axis lift, drag and side force → body axes ([aerodynamics page](aerodynamics.md));
   - **ground contact**: one spring–damper per contact point ([contact page](ground-contact-and-crashes.md));
   - **perturbation**: `env.ext_force_b` and `env.ext_moment_b`, zero by default;
   - the sum ΣF, ΣM plus gravity, which goes into the rigid-body equations.
4. **RK4** combines the four stage derivatives into the next state ([integration page](integration.md)).

The outputs (airspeed, α, loads, ...) describe the state at the *start* of the step, because they come from the first RK4 stage.

### Propeller forces on a fixed-wing

Thrust acts along body x at the point `prop_axis_offset`. On the flying wing (a pusher) it sits 15 cm behind the CG and 2 cm above it. Behind the CG doesn't matter for thrust along x, but the thrust line above the CG gives a small nose-down moment (−0.02 m · T). The propeller adds two more moments:

- its reaction torque `−spin · Q` about x;
- the gyroscopic moment `−ω × H_prop` with `H_prop = spin · J_rotor Ω e_x`. Yawing a spinning prop pitches the aircraft.

### Surface mixer (elevons)

Controllers and aerodynamic models work with four *virtual* surfaces, `[δa, δe, δr, δf]` (Beard & McLain signs: +δa rolls right, +δe pitches nose-down, +δr yaws nose-left). A vehicle can have a different physical layout through `FixedWing.surface_mix`:

```
physical command = surface_mix @ [δa, δe, δr, δf]
aero model sees  = surface_unmix @ physical positions
```

The flying wing has two elevons, each positive trailing-edge down:

```
left  = δe + δa
right = δe − δa
δe = (left + right) / 2,   δa = (left − right) / 2
```

Deflection limits (±25°), lag (30 ms) and rate limit apply **per physical surface**. When the pilot asks for full pitch and full roll together, one elevon saturates first, as on the real aircraft. A trim result (`TrimResult.act_cmd`) stays in virtual units.

## 4. Fixed-wing command mapping

| `cmd.mode` | Aileron | Elevator | Rudder |
|---|---|---|---|
| 0 manual | `δa = roll · δa_max` | `δe = −pitch · δe_max` | `δr = −yaw · δr_max` |
| 1 stabilised | `kp (φ_des − φ) − kd p`, with `φ_des = roll · φ_max` | PI on θ plus `kd q`, with `θ_des = pitch · θ_max + θ_offset` | manual plus `k_yaw_damp · r` |

The two modes are **blended** linearly by `mode`, so `mode` is differentiable as well. Throttle passes straight through to the motor or engine, and `arm = 0` cuts it.

The multirotor flight controller (Acro and Angle, with `mode_lock` for the fixed-mode presets `quad_x250_acro` and `quad_x250_angle`) is described in [rotors-and-propellers.md](rotors-and-propellers.md#5-quad-flight-controller-and-mixer).

## 5. Dynamic modes

Linearising one step at trim (`trim.linearize`, exact `jacfwd`) and taking the eigenvalues gives the classical modes. The modes are classified by eigenvector participation in [tools/make_figures.py](../../tools/make_figures.py).

![Rigid-body modes at trim](../../media/modes_pole_map.png)

| Aircraft (trim) | Short period | Phugoid | Dutch roll | Roll subsidence | Spiral |
|---|---|---|---|---|---|
| Aerosonde (25 m/s) | −4.65 ± 9.66j, ζ 0.43, 0.65 s | −0.14 ± 0.48j, ζ 0.28, 13.0 s | −1.11 ± 4.54j, ζ 0.24, 1.4 s | −21.3 (τ 0.05 s) | **+0.095** (doubles in 7.3 s) |
| Cessna 172P (50 m/s) | −4.47 ± 5.35j, ζ 0.64, 1.2 s | −0.029 ± 0.26j, ζ 0.11, 24.3 s | −0.46 ± 2.30j, ζ 0.20, 2.7 s | −6.84 (τ 0.15 s) | −0.021 (τ 47 s) |
| Flying wing (14 m/s) | −7.87 ± 9.54j, ζ 0.64, 0.66 s | −0.15 ± 0.95j, ζ 0.15, 6.6 s | −0.62 ± 5.06j, ζ 0.12, 1.2 s | −14.8 (τ 0.07 s) | +0.0013 (neutral: doubles in 9 min) |

What the table says about flying the three aircraft:

- **Phugoid periods** are within 15 % of the Lanchester estimate `T ≈ π√2 · V/g` (11.3 s, 22.6 s, 6.3 s). That is a good check on mass, trim and drag.
- **Short period.** The flying wing is fast and well damped (ζ 0.64, 0.65 s period), because its small inertia (J_yy = 0.017 kg m²) meets a large pitch damping. It feels "twitchy" in pitch. The 30 ms elevon lag is already a noticeable part of that loop.
- **Spiral.** The Aerosonde is spirally unstable, as is typical (Beard & McLain report the same). Hands off, the bank angle slowly grows. The C172 is spirally stable. The flying wing's spiral is neutral at cruise: its doubling time of about 9 minutes is far above the 12 s that MIL-F-8785C asks for (Level 1). It gets more divergent at low speed, where `C_lr` (∝ C_L) dominates: it doubles in about 15 s at 11 m/s and 7 s at 9 m/s. At 18 m/s it is stable. The 6° dihedral is what makes it this benign; the same wing with 4° doubled in 48 s at cruise.
- **Dutch roll.** The flying wing has no fin: its winglets provide all of the weathercock stability and yaw damping. They are sized (15 cm) for ζ 0.12 and ζω_n = 0.62 rad/s, above the MIL-F-8785C Level-1 minimum (ζ ≥ 0.08, ζω_n ≥ 0.15 rad/s). With 9 cm winglets ζ is 0.04, and 12 cm sits right at the limit (0.08). With the strong dihedral effect from 6° dihedral plus sweep, the residual wobble shows mostly as rocking in roll. `k_yaw_damp` is 0 because there is no rudder to damp it with.

For the RL and BPTT work, these eigenvalues explain where gradients explode. Any unstable mode (spiral here, attitude for the quad) makes `∂x_T/∂x_0` grow like `e^{λT}`. See the thesis lessons in the [research summary](../../research/flight-simulation-research.md).

## Status

| Concept | Code today | Target / open |
|---|---|---|
| 6-DOF rigid body, quaternion, flat non-rotating NED | done | — |
| Constant mass and inertia | done | CG and payload perturbations planned (`fdm/perturbations.py`) |
| Controller at physics rate, ZOH | done | separate control rate and delays planned (`sim/rollout.py`, `fdm/delays.py`) |
| Actuator lag + smooth rate limit, per physical surface | done | — |
| Surface mixer (elevons) | done (`surface_mix`, `surface_unmix`) | own aircraft from the editor have any mix, also V-tails and flaperons ([mixing](aircraft-editor.md#4-control-surfaces)) |
| Propeller thrust offset, reaction torque, gyroscopic moment | done | slipstream over the wing and tail only in the C172 (JSBSim tree) |
| Mode classification in docs | generated by `make_figures.py modes` | — |
