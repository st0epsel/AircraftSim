# Rotors and propellers

Propellers and rotors are where the model is most visibly non-linear. Thrust goes with the *square* of the rotational speed, falls off with airspeed, and the speed itself comes from a balance between motor torque and propeller drag torque. This page shows each of those curves for our models, then the quad's flight controller and mixer and how to design its values, and then what we still leave out.

Code: `ElectricPropulsion`, `PistonPropulsion` in [fixed_wing.py](../../src/aircraftsim/fdm/models/fixed_wing.py); [multirotor.py](../../src/aircraftsim/fdm/models/multirotor.py); parameters in [aircraft/](../../src/aircraftsim/aircraft/).

## 1. Propeller coefficients

A propeller of diameter D turning at n rev/s in an axial flow V is described by its **advance ratio** `J = V/(nD)`, the distance it advances per revolution relative to its size:

```
T = C_T(J) ρ n² D⁴        Q = C_Q(J) ρ n² D⁵        P = 2π n Q = C_P(J) ρ n³ D⁵
η = T V / P = J C_T / C_P
```

![Propeller coefficients, efficiency and thrust lapse](../../media/propellers.png)

**Electric props** (Aerosonde, flying wing) use Beard & McLain's quadratic fits:
- `C_T(J) = C_T0 + C_T1 J + C_T2 J²`, and the same form for `C_Q`.
- Multiplied out, `T = ρD⁴/(4π²) C_T0 ω² + ρD³/(2π) C_T1 V ω + ρD² C_T2 V²`, with no division by n. So the model is smooth through standstill (ω = 0) and windmilling.
- The flying wing reuses the Aerosonde's coefficient fit on a 7″ prop, which is a fair approximation for a fixed-pitch prop of similar pitch ratio.
- Thrust reaches zero at J ≈ 0.75, and peak efficiency is 0.83 at J ≈ 0.55.

**C172P** uses JSBSim's measured `C_T(J)` and `C_P(J)` tables for its fixed-pitch 75″ prop. Efficiency rises to about 0.85 at J ≈ 0.8–1.

**Thrust lapse** (right panel). At full throttle, thrust falls with airspeed:
- strongly for the small electric props, which have a low pitch speed: the Aerosonde's thrust is gone at 1.6× cruise;
- weakly for the C172's cruise prop.

This is why thrust is not a constant "throttle × T_max" in any of our models.

## 2. Motor and engine: where the speed comes from

The prop speed Ω is a state, `J_rotor Ω̇ = Q_motor − Q_prop`, and settles where the two torque curves cross.

**DC motor** (electric):

```
Q_motor = K_Q ( (throttle · V_batt − K_V Ω) / R − i0 )
```

This is a falling straight line in Ω: back-EMF reduces the current as the motor speeds up.

**Piston engine** (C172):

```
Q_eng = (idle + (1 − idle) · throttle) · σ^k · min(Q_max, P_max / Ω) − friction · Ω
```

It is roughly constant torque at a fixed throttle, capped at rated power, with density lapse σ^k and a smooth rev limiter.

![Motor/engine torque vs propeller load](../../media/motor_operating_point.png)

The prop load is roughly quadratic in rpm and shifts right as airspeed rises (at higher J the prop needs more rpm to absorb the same torque). The operating point is the crossing:
- the flying wing at full throttle and standstill: 15 600 rpm, 7.8 N static thrust (thrust-to-weight 0.93);
- 50 % throttle gives *not* 50 % thrust: thrust ∝ ω², and ω is set by the crossing.

> The C172's prop load at 55 m/s has a bump around 1100 rpm. At such low rpm, J is beyond the end of JSBSim's table and the lookup clamps. That state is never reached in flight.

## 3. Quad rotors: thrust ∝ ω²

The quad model is simpler than the electric fixed-wing propulsion. Each rotor has:
- **thrust** `T_i = k_T ω_i²` along −z_body;
- **drag torque** `Q_i = k_Q ω_i²` about z, signed by its spin direction;
- a first-order **motor lag** `ω̇ = (ω_cmd − ω)/τ` with τ = 30 ms, standing in for the ESC and motor. There is no DC-motor model.

![Quad rotor: per-rotor curves, mixer, airmode, missing inflow effects](../../media/quad_rotor.png)

- **Top left.** The quadratic `T(ω)`. Hover is at 14 300 rpm (each rotor carries a quarter of 0.6 kg · g = 1.47 N). Full speed is 26 700 rpm with thrust-to-weight 3.5. `k_Q/k_T` = 16 mm. That ratio is the yaw authority: yaw comes only from the difference in drag torques, which is why quads yaw slowly.
- **Rotor inertia.**
  - Spinning a rotor up gives a yaw *kick* `−J_r Σ spin_i ω̇_i`, which the yaw loop feels before the drag torque settles.
  - Rotating the frame gives the gyroscopic moment `−ω × H_r`.
- **Drag.**
  - Rotor drag `−k_drag (Σω_i) v_xy`: blade flapping and induced drag tilt the thrust against the horizontal velocity. It is linear in speed, the dominant drag of a quad at low speed.
  - Quadratic body drag on top.

## 4. Throttle to thrust: linear, by design

The flight controller doesn't command rotor speeds directly. The **mixer works in thrust units**:
1. The collective is `throttle × T_max,est`. The torques come from the rate loop.
2. The allocation matrix is solved for the four rotor thrusts.
3. Each thrust is converted to a speed command `ω_cmd = √(T_i / k_T)`.

This square root cancels the ω² non-linearity. **Collective thrust is linear in the throttle stick** (top right, blue), and hover sits at 29 % throttle. A naive mapping ω ∝ throttle would give the quadratic red curve, with hover at 53 % and very soft control below it. Betaflight calls the same idea "thrust linearisation".

## 5. Quad flight controller and mixer

The controller runs once per physics step at 480 Hz, in JAX.

- **Acro** (`mode` 0). Sticks command body rates through an RC rate curve, `rate = s (c + (r_max − c)|s|³)`.
- **Angle** (`mode` 1). Roll and pitch sticks command a tilt of up to `tilt_max`. The tilt *error vector* between the current and the desired body z axis becomes roll and pitch rate setpoints. There are no Euler angles, so it recovers from inverted. Yaw stays a rate command.
- **`mode_lock`.** `quad_x250_acro` and `quad_x250_angle` ignore the transmitter's mode switch, like a flight controller configured without one. The HUD shows the effective mode.
- **Rate loop.** A PI controller on body rates, optionally with D on the low-passed measured rate. Its output is multiplied by the controller's **own inertia estimate** `J_est`, with gyroscopic feed-forward, so randomising the plant doesn't retune the controller. Integrators reset at zero throttle.
- **Airmode** (bottom left). When a rotor would hit its maximum or drop below idle (4 %), the collective is shifted smoothly so that the torque commands keep priority. In the figure, at full throttle the collective (dashed) gives way and stays below 1, so the roll differential survives. Near idle the collective is lifted. Airmode is active above 3 % throttle, so an armed quad on the ground doesn't hop.

All saturations are smooth (softplus, soft-clip, log-sum-exp min/max), so the step stays differentiable.

## 6. Designing the controller

Aircraft from the editor use the same controller with a mixer for any arrangement of motors ([control setups](control-setups.md#5-the-built-in-controller)). Their values belong to the aircraft: a stabilised setup starts from shared values and stores what differs.

The structure of section 5 is fixed. Its values are a **design**: a small file that can be edited in the viewer and used on any quad.

| Value | Unit | What it does |
|---|---|---|
| P (roll, pitch, yaw) | 1/s | angular acceleration per rate error; sets how quickly the quad follows |
| I | 1/s² | removes a lasting error, for example from an off-centre battery |
| D | – | brakes a fast rotation. Works on the *measured* rate through a low-pass, so a stick movement gives no kick. Off by default |
| Angle strength | 1/s | Angle mode: rate command per tilt error |
| Largest tilt | ° | Angle mode: tilt at full stick |
| Stick rates | °/s | rate per stick around the centre, and at full stick |
| Mode | | switchable, only Acro or only Angle |

**Why one design fits many quads.** P, I and D command angular *accelerations*. The mixer turns them into motor thrust with the quad's own inertia. A design therefore flies the same on a small and a large quad, as long as the motors react equally fast. The motor lag τ is what limits it.

**The rate loop.** With the inertia divided out, a rate axis is an integrator behind the motor lag. The controller holds its output for one step of Δt, which on average costs half a step of delay:

```
L(s) = (P + I/s + D s/(1 + T_D s)) · 1/(s (1 + τ s)) · e^(−0.5 Δt s)
```

- The **crossover** ω_c, where |L| = 1, is the speed of the loop.
- The **phase margin** is what is left to −180° at ω_c. Around 60° settles without swinging. Below about 35° it visibly rings, at 0° it oscillates by itself.
- The **gain margin** says by which factor P, I and D could all be raised until that happens.
- With P alone, 60° needs ω_c τ = tan 30° ≈ 0.58. A quad with 30 ms motors gets about 19 rad/s. D adds phase and allows more.

The designer doesn't use this formula for its numbers. It takes the linearised **simulation model** at hover, cuts the loop at the gyro and evaluates it frequency by frequency. Discrete steps, idle limits, rotor inertia (yaw) and off-centre weights are therefore included. The damping comes from the closed loop: eigenvalues λ of one physics step, `s = ln λ / Δt`, damping `ζ = −Re s / |s|` of the least damped oscillation.

**Step responses** are flights of the real model from hover, once with a small step and once with full stick. The small one shows the linear behaviour, the large one what remains when motors reach their limits.

**Suggested values** (only on request) follow from one choice between gentle and quick:

1. The slider sets ω_c between 0.25/τ and 1/τ.
2. I = P ω_c/15, which costs 4° of phase.
3. D is the smallest value that leaves 60° of phase margin. If the gain margin would fall below 2.5, ω_c is lowered instead.
4. Yaw is set for 0.6 of that speed, with I = P ω_c/5 and no D. The propellers' drag torque is weak, so its motors reach their limits early. The reaction to the rotors' own spin-up answers much faster than that torque and would hide it, so P is calculated from the motor lag alone and then checked with the real loop.
5. The angle strength is the largest one for which the outer loop keeps 65°.

**Limits.** The simulated gyro has no noise. On a real quad, D amplifies noise and heats the motors, so large D looks better here than it is.

## 7. What is not modelled (yet)

At a fixed rotor speed, real rotor thrust depends on the inflow through the disc. Momentum theory gives `T = 2ρA v_i (V_c + v_i)`, and for our 5″ props the hover induced velocity is `v_h = √(T/2ρA)` ≈ 6.9 m/s. Bottom right of the figure. This table is about the quads written in Python (`quad_x250`). Every aircraft from the editor, also a copied quad, uses measured propeller curves and motors instead: thrust falls with the speed along the axis and rises against it.

| Effect | Real rotor | Our quad |
|---|---|---|
| Axial climb | thrust falls as the advance ratio rises (illustrated with the C_T(J) curve) | constant at a given ω |
| Fast descent, 0.5–1.5 v_h (≈ 3.5–10 m/s) | **vortex ring state**: thrust fluctuates and drops; a known cause of quad "wobble" and crashes in steep descents | not modelled |
| Forward flight | translational lift: more thrust per ω at a moderate edgewise speed | not modelled; only rotor drag |
| Ground effect | Cheeseman–Bennett: `T_IGE/T_OGE = 1/(1 − (R/4z)²)`, +7 % at z = R | not modelled |
| Battery | voltage sag under load lowers ω_max | [battery model](electric-power.md); quads in Python: constant ω_max |
| Motor, ESC | current limit, non-linear ESC response | first-order lag |

Fixed-wing propellers already have the inflow dependence through `C_T(J)`. For the quad, the natural next step is to reuse that: a `C_T(J_axial)` correction, or blade-element momentum with an inflow state, plus a VRS-region thrust loss. Each is a smooth function and fits the differentiable core.

## Status

| Concept | Code today | Target / open |
|---|---|---|
| Electric prop: quadratic C_T(J), C_Q(J), DC motor, prop-speed state | done (Aerosonde, flying wing) | — (own aircraft use measured props from the UIUC database) |
| Piston engine + JSBSim C_T/C_P tables | done (C172) | — |
| Quad: T = k_T ω², Q = k_Q ω², motor lag, rotor inertia, rotor drag | done | — |
| Thrust-linear mixer, airmode, Acro/Angle, mode lock | done | — |
| Controller designs, margins, step responses, suggested values | done ([controllers.py](../../src/aircraftsim/hangar/controllers.py), [tuning.py](../../src/aircraftsim/hangar/tuning.py)) | fixed-wing designs |
| Quad inflow along the axis | done for aircraft of the editor (tested) | — |
| Vortex ring state, translational lift, rotor ground effect | **not modelled** | open |
| Battery sag, motor current limit | done ([power.py](../../src/aircraftsim/fdm/power.py)); the quads in Python have an ideal supply | — |
