# Electric power

Aircraft built in the [editor](aircraft-editor.md) fly on a modelled battery, ESCs, motors and propellers. This page says what is modelled, what the pilot notices, and how to switch it off for training.

Code: [power.py](../../src/aircraftsim/fdm/power.py) (`Battery`, `ElectricDrive`, `LinearDrive`, `RotorSupply`), used by [assembled.py](../../src/aircraftsim/fdm/models/assembled.py) and [multirotor.py](../../src/aircraftsim/fdm/models/multirotor.py). The propeller curves themselves are on the [rotor page](rotors-and-propellers.md).

## 1. Three ways to supply an aircraft

| Supply | State | Voltage | Use |
|---|---|---|---|
| **Realistic** | charge `s` (1 = full) | falls with charge and with current | flying as in reality |
| **Endless** | charge, but it never falls | still sags with current | practising without landing to recharge |
| **None** (`battery=None`) | none | constant | training: one state less, the fastest step |

"Endless" is a setting in the viewer and changes one number (`drain` = 0), so nothing is recompiled. "None" is a choice when the model is built: `build(battery=False)`.

## 2. Battery

```
V_oc(s)    = cells · v(s)                 open-circuit voltage, smooth curve through a table
V          = V_oc(s) − R_b I              voltage under load
ds/dt      = − drain · I / (3600 · C)     C in Ah
```

- `v(s)` is the usual resting curve of a lithium-polymer cell: 4.20 V full, 3.84 V at half charge, 3.27 V empty. It is flat in the middle and drops quickly at the end, so the last 10 % go faster than the rest.
- `R_b` is the resistance of the whole pack. If the user doesn't know it, the editor estimates it from capacity and C rating.
- **Not modelled:** temperature, ageing, the slow recovery of the voltage after a load.

## 3. ESC and motor

Each motor i turns at Ω_i, a state of its own:

```
I_i       = (u_i V − K_i Ω_i) / R_i              motor current; R_i = winding + ESC
J_i dΩ/dt = K_i (I_i − I0_i) − Q_prop,i(Ω_i, V_axial,i)
I         = Σ u_i I_i + I_electronics            battery current: the ESC works like a step-down converter
```

`K_i = 60 / (2π · Kv)`. V and I depend on each other, so each step solves one scalar equation with a fixed number of Newton iterations. That keeps the step differentiable and equally long every time.

Three limits, all smooth:

- **Current limit.** The ESC reduces the throttle so that `I_i` stays below its limit.
- **Freewheeling.** On aeroplanes the current doesn't go below zero, so a closed throttle lets the propeller windmill instead of braking it.
- **Low-voltage cut-off.** The ESC takes back as much current as is needed to keep the voltage under load at the cut-off (3.3 V per cell by default). An empty battery, or one that is too weak for its motors, gives less thrust and doesn't stop suddenly. The electronics and servos keep working, so the aircraft can still be landed.

## 4. Propeller position

Every propeller has a position and an axis. Its axial airspeed includes the rotation of the aircraft (`v + ω × r`), and its thrust acts where it sits. A motor off the centre line therefore yaws the aircraft, and a tilted one pitches it. Reaction torque and gyroscopic moment are the same as for the built-in aircraft.

**Slipstream.** A surface behind a propeller feels the extra dynamic pressure of the jet, `Δq = T / A` (momentum theory, fully developed jet), over the part of its span that lies in it. This gives a tractor aircraft rudder and elevator at standstill. A pusher's elevons in front of the propeller get none. The faster flow over the fixed part of the wing is not modelled.

## Simple thrust

An early design has no motor yet. `LinearDrive` replaces the whole drive by a straight line:

```
T_target = T_0 + u (T_1 − T_0)          u = throttle, 0 to 1
dT/dt    = (T_target − T) / τ
F        = T · max(1 − V_a / V_0, 0)     only if V_0 is given
```

T_0 and T_1 are the thrust at 0 % and 100 %. Without V_0 the airspeed plays no part, so the drive is too good at high speed: a real propeller loses thrust there. V_0 is the airspeed at which the thrust is gone; in between it falls in a straight line. There is no reaction torque, no gyroscopic moment and no current. Position, thrust line and slipstream (with a jet diameter) work as for a propeller. Disarmed counts as 0 %, so the unit still gives T_0.

## 5. Quads

The quad's flight controller commands rotor speeds ([rotor page](rotors-and-propellers.md#5-quad-flight-controller-and-mixer)). With a battery:

- the electrical power follows from the rotor drag torque, `P = Σ (Q_i + K I0) ω_i + R I_i²`;
- the voltage under that power limits the reachable speed: `K ω_max + R I(ω_max) = V`. As the battery empties, full throttle gives less thrust, and hover needs more stick;
- the **motor lag** is computed instead of assumed: `1/τ = (K²/R + 2 k_Q ω_hover) / J`. Bigger propellers have more inertia and react more slowly, and that limits how firmly a controller can hold the quad.

The lag formula gives 24 ms for typical 5-inch parts. The hand-set value of `quad_x250` is 30 ms, which includes the delay of the ESC.

## 6. What the viewer shows

Charge in %, voltage and current, in all three displays, and only for aircraft with a battery. The charge turns yellow below 30 % and red below 15 %.

## Status

| Concept | Code today | Target / open |
|---|---|---|
| Battery with charge, sag, cut-off, endless mode, or none | done (`Battery`) | — |
| N motors with ESC limit, freewheeling, own position and axis | done (`ElectricDrive`) | — |
| Simple thrust: linear in the throttle and, if wanted, in the airspeed | done (`LinearDrive`), aeroplanes only | — |
| Slipstream over movable surfaces | done, `Δq = T/A` | over the fixed wing: only if flight data show the need |
| Quad: battery limits rotor speed, computed motor lag | done (`RotorSupply`) | inflow effects, see the [rotor page](rotors-and-propellers.md) |
| Batteries for all aircraft | done, except the Cessna and other simple thrust units | — |
