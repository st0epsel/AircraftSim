# Control setups, outputs and hovering aircraft

Code: [fdm/models/airframe.py](../../src/aircraftsim/fdm/models/airframe.py) (one model for all aircraft of the editor, and its built-in controller), [hangar/setups.py](../../src/aircraftsim/hangar/setups.py) (setups, channels, outputs, parameters), [sources/fdm_source.py](../../src/aircraftsim/sources/fdm_source.py) (changing over in flight).

## 1. One kind of aircraft

There is no "aeroplane" or "quadcopter" to choose. What an aircraft can do follows from its parts:

- **It glides** if a body is marked as wing.
- **It hovers** if its lifting motors (thrust more than 45° upwards, or tiltable to there) can carry its weight and control roll, pitch, yaw and climb independently.

ArduPilot separates the two as ArduCopter and ArduPlane, two programs of one project. Its ArduPlane also flies aircraft that can do both ("QuadPlane"). A hovering aircraft needs a controller, since nothing else keeps it upright, and a faster one. So it is simulated at 480 Hz instead of 240 Hz.

## 2. Outputs

An output is something a controller can move. The aircraft lists them in this order:

| Output | Value | Moves |
|---|---|---|
| control surface, e.g. `aileron_left` | degrees, trailing edge down positive | its hinge, with lag, speed and end stops |
| tilt servo, e.g. `tilt_left` | degrees, 0 forward and 90 up for a normal mount | one or more tilt mounts |
| motor, e.g. `motor_1` | 0..1 | the ESC's duty, 5 ms late |

A motor's thrust is not set directly. The duty gives a voltage, the voltage a current, and motor, propeller and airspeed do the rest ([electric power](electric-power.md)).

## 3. Setups

An aircraft has a list of **control setups**, one of them the default. A setup says who turns the sticks into outputs. Each one is a [block diagram](block-diagrams.md): one of three ready-made ones, or one of your own.

| Diagram | Outputs come from |
|---|---|
| **Direct** (ready-made) | a table: every stick function against every output |
| **Stabilised** (ready-made) | the built-in controller (section 5), then the same table for the surfaces |
| **Code** (ready-made) | a file of yours in `controllers/` ([signal channels](signal-channels.md)) |
| **Your own** | whatever you draw, also with the built-in controller, the table and files as blocks |

An aircraft can have any number of each, for example a gentle and an aggressive direct one.

**Controllers are shared, values belong to the aircraft.** A setup stores which controller it uses, the values that differ from the controller's own, the changed cells of the table, the routing of the transmitter's channels, and how the [displays](block-diagrams.md#9-displays) are arranged (`board`: order and curves). One file can so fly many aircraft with different values, and changing the file changes all of them. Copying an aircraft copies its setups.

An aircraft keeps its setups in `aircraft.json`. (Files `hangar/setups/<name>.json` are from before the aircraft that come with the program could be changed. They are still read, and move into the aircraft's folder with its first change.)

**Changing in flight.** The next setup takes over at the next frame, without a jump of the simulation: it starts with fresh integrators, and its commands go through the same servos and motors. All setups of an aircraft are loaded and compiled with it. In a code setup, the key that takes the controls back lets the built-in controller fly, with the values of the first stabilised setup.

## 4. Channels and the table

The transmitter's channels are given to **functions**: roll, pitch, yaw, throttle, flight mode, arm, flaps, brake, transition, and six free ones (−1..1). Free ones get a name from a list (Gear, Lights, Camera tilt …) or one of your own. A setup can route a function differently from the usual one. Code sees all functions, the free ones as `rc.aux[0]` to `rc.aux[5]`.

The table of a direct setup says how far an output goes at full deflection of a function: degrees for surfaces and tilts, a share for motors. An output is the sum of its row, plus its zero-point, within its end stops. It starts with what *Control surfaces* says and with every motor on the throttle. Only cells you change are stored, so a later change of the surfaces still reaches the others.

## 5. The built-in controller

**In hover** it is the controller of [Rotors and propellers](rotors-and-propellers.md): sticks to body rates (Acro) or tilt (Angle), a PID per axis, then thrusts. How the torques are shared among motors is worked out for each aircraft. With `B` the effect of every lifting motor and tilt servo on lift, roll, pitch and yaw, it uses the smallest movements that give the wanted effect, `B⁺`. For a normal quad this is the same mixer as before; it also covers three, six or eight motors and tilting ones, which make yaw by tilting left and right against each other.

The wanted thrust becomes a duty by inverting motor and propeller at standstill and the battery's present voltage.

**In wing flight** it is the stabilised mode of the aeroplanes: bank and pitch angle from the sticks, damping, an integrator on pitch.

**Between the two** there is the function *transition*: 0 is hover, 1 is wing flight. With `V` the airspeed:

`w = transition · S((V − V₁) / (V₂ − V₁))`, `S` a smooth step from 0 to 1

- *Hover to wing:* the throttle stick goes to the forward motors. The lifting motors carry what the wing doesn't yet, `m g (1 − V²/V₂²)`, and damp the climb. Their thrust and torques fade with `1 − w`, and they are off above `V₂`. Tilting motors go a third of the way at once and the rest with `w`.
- *Wing to hover:* the lifting motors take over at once, the forward ones stop, and drag slows the aircraft down.
- The surfaces work all the time. They have no effect without airspeed.

An aircraft that hovers and glides starts in Angle mode. In a fast vertical climb the air pushes on its tail from above, and in Acro it loops at full throttle.

`V₁` and `V₂` start at 0.8 and 1.2 times the stall speed.

## 6. Tilt mounts

A *tilt mount* is a part with a pivot, an axis, two end angles and a servo speed. A motor and a servo are its children. The motor is drawn at 0°. Turning by `θ` about the axis moves the propeller's hub and its thrust line. Its angular momentum `J ω` turns with them, which acts on the aircraft as `−θ̇ × J ω`. A mount can follow another mount's servo; both then share an output.

Left out: the shift of the centre of gravity, and the changed airflow around the turned motor.

## 7. With ArduPilot

`aircraftsim sitl` flies these aircraft with ArduPilot's *QuadPlane* and prints the parameters for it. ArduPilot's firmware of December 2026, on the PC, flew both examples from hover to wing flight and back. The winged quad needs more than three quarters of the throttle for it: ArduPilot keeps its lifting motors running at first, and they brake.

## 8. Differences from the old models

- A quad's thrust now depends on its speed through the air: it gets weaker in a fast climb and stronger in a descent, as measured for its propeller.
- Its motors have their real dynamics instead of a fixed lag. In hover both give the same lag.
- Propellers of aeroplanes have rotor drag, and their spin-up turns the aircraft against it.
- Left out: the propellers' downwash on a wing in hover, and the airflow of one rotor through another.

## Status

| Concept | Code today | Target / open |
|---|---|---|
| One model with any number of motors, wing optional | done for all aircraft (tested against both old models) | the versions in Python keep the old models, as a reference for tests |
| Setups as diagrams, three of them ready-made; values and routing per aircraft | done (tested) | — |
| Order and curves of the [displays](block-diagrams.md#9-displays), per setup | done (tested) | — |
| Hover, transition and wing flight | done (tested with a winged quad and a tiltrotor) | controller for aircraft that stand on their tail: open |
| ArduPilot's QuadPlane | done; both examples flown with the real firmware on the PC | on a flight controller: open |
| Tilt mounts | done (tested) | moving centre of gravity: open |
| Downwash in hover | — | open |
