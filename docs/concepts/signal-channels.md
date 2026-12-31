# Signal channels and flight code

Code: [control/channels.py](../../src/aircraftsim/control/channels.py) (channels), [control/loop.py](../../src/aircraftsim/control/loop.py) (closed loop in JAX), [control/node.py](../../src/aircraftsim/control/node.py) (Python scripts), [control/cpp/flight_code.h](../../src/aircraftsim/control/cpp/flight_code.h) (C++), [control/program.py](../../src/aircraftsim/control/program.py) (files, processes, time limits). How to write one, step by step: [Writing controllers](../writing-controllers.md).

**Flight code** is a controller you write yourself. It reads **channels** (what a flight controller on board would know) and writes a **command**. The simulator stays the plant: flight code never sees or changes anything else.

## 1. Three kinds

| Kind | File | Runs | Trainable with gradients | On a microcontroller |
|---|---|---|---|---|
| Python script | `.py` with `@node` functions | in a process of its own | no | has to be rewritten |
| JAX controller | `.py` with a module-level `controller` | inside the simulation step | **yes** | export its weights to C++ |
| C++ | `.cpp` | compiled, in a process of its own | no | the same file |

All three use the same channels, units, signs and rates, so a controller can move from one to the next.

## 2. The channels

SI units and radians. World axes are north, east, down (NED); body axes are forward, right, down (FRD), as in ArduPilot. Every value is a `float32`.

| Channel | Fields | Meaning |
|---|---|---|
| `/time` | `t`, `dt` | time since the start [s]; time since this controller's last update [s] |
| `/rc` | `roll`, `pitch`, `yaw` | sticks −1..1: right, nose up and nose right are positive |
| | `throttle`, `mode`, `arm`, `flaps`, `brake`, `transition` | 0..1. `transition`: 0 hover, 1 wing flight |
| | `aux` (6) | −1..1, the free functions. A [control setup](control-setups.md#4-channels-and-the-table) gives them channels and names |
| `/imu` | `gyro` (3) | body rates [rad/s] |
| | `accel` (3) | specific force [m/s²], averaged over the last physics step. At rest and level it reads (0, 0, −9.81) |
| `/attitude` | `quat` (4), `euler` (3) | body → NED as w, x, y, z; roll, pitch, yaw [rad] |
| `/position` | `ned` (3), `height` | place [m]; height above the ground [m] |
| `/velocity` | `ned` (3) | [m/s] |
| `/airspeed` | `speed` | true airspeed [m/s] |
| `/magnetometer` | `field` (3) | the Earth's magnetic field in body axes [µT] |
| `/gps` | `ned` (3), `velocity` (3), `fresh` | place [m] and velocity [m/s], NED; 1 if this is a new measurement. Not filled in by the ArduPilot adapters yet |
| `/battery` | `charge`, `voltage`, `current` | 0..1, V, A. All zero for an aircraft without a battery model |
| `/course` | `active`, `gate` (3), `heading` | 1 if the world has a course; centre of the next gate [m, NED]; its direction of passage [rad]. How much a [tilted](gates.md#1-geometry) gate climbs isn't in it; the direction of the line is |
| | `point` (3), `direction` (3) | nearest point on the course line [m, NED] and the unit vector along the line there |
| `/obstacles` | `active`, `distance`, `direction` (3) | 1 if the world has obstacles; distance from the centre of gravity to the nearest surface [m]; unit vector to it, NED. The ground doesn't count |

**These are exact values.** Real sensors are noisy, biased and late. A controller that flies here can still fail on the aircraft for that reason. In a [block diagram](block-diagrams.md#5-sensors) every channel can be read with noise, also by a file with flight code. `/position`, `/velocity` and `/attitude` are what an estimator (ArduPilot's EKF) would deliver, not raw sensors. `/course` and `/obstacles` are updated once per frame (60 Hz) and don't exist on ArduPilot.

## 3. The commands

A controller writes one of three levels. The higher the level, the more of the built-in controller still flies.

| Channel | Values | What happens with it |
|---|---|---|
| `/cmd/sticks` | roll, pitch, yaw −1..1, throttle 0..1, mode 0..1 | Takes the place of the pilot's sticks. The built-in controller flies as always. |
| `/cmd/torque` | roll, pitch, yaw −1..1, throttle 0..1 | The input of ArduPilot's mixer. **Use this level for code that shall run there.** |
| `/cmd/actuators` | one value per motor and surface | Directly to the motors and servos |

**Torque on a multirotor.** Like the mixer of ArduPilot's `AP_MotorsMatrix`, each rotor gets a share of its largest thrust:

`share = throttle + ½ (roll · a_roll + pitch · a_pitch + yaw · a_yaw)`

with factors `a` from −1 to 1 by the rotor's position and direction of rotation. So `throttle` is the collective thrust as a share of the largest one, and a full roll command moves the rotors by ±50 %. If a rotor would leave its range, the collective thrust is shifted to keep the torques, as in the built-in controller (airmode, [Rotors and propellers](rotors-and-propellers.md)). ArduPilot decides differently in detail when several axes saturate at once.

**Torque on an aircraft that hovers and glides.** Both at once: the surfaces follow roll, pitch and yaw, the lifting motors the mixer above, with a share that fades as the wing takes over. `throttle` goes to the lifting motors in hover and to the forward ones in wing flight. Tilt servos follow *transition*, and yaw and roll while hovering.

**Torque on a fixed-wing aircraft.** Aileron, elevator and rudder as shares of their travel, positive in the same direction as the sticks. The trim for level flight at cruise speed is added, like a servo trim.

**Actuators.** One value per output, in the order the step *Controls* lists them: surfaces −1..1 as shares of their travel to each side, tilt servos 0..1 from one end to the other, motors 0..1 as the ESC's signal. For the aircraft written in Python (`quad_x250`, `aerosonde` …) it is simpler: motors 0..1 as a share of the largest speed, in the order front right, rear right, rear left, front left; or surfaces, then the throttle.

`/debug/<name>` takes any number of your own values (at most 16). They are shown live and recorded with the flight.

## 4. Time

- **In step with the simulation.** The simulation waits for the controller. The same flight gives the same result every time, on any computer.
- **Fixed rates.** A controller names its rate. It is rounded to a whole fraction of the physics rate (480 Hz if the aircraft can hover, otherwise 240 Hz): 400 Hz becomes 480 Hz on a quad. `dt` is always the real value.
- **Hold.** Between two updates the command stays as it is.
- **No delay.** A command acts in the physics step whose measurements it has seen. A real flight controller is one to two cycles later.

## 5. Who flies

The pilot can always take over, with a key or a transmitter switch (*Own code on / off*). Then the sticks work as without flight code. Flight code is switched off by itself, with a message, when

- it raises an error, crashes, or ends,
- it writes a value that isn't a number,
- it is too slow: one update takes more than 250 ms, or the updates of a second take more than half of that second,
- the transmitter signal is lost. The normal failsafe flies then, and the code comes back with the signal.

After one of the first three it stays off until the next reset. Every time it is switched on it is **reset**: a Python script is loaded again, C++ gets a call of `reset()`, a JAX controller its first memory. Limits and commands are clipped to their range, so a wrong value can't break the simulation.

Runs flown with flight code are stored with its name and [ranked separately](races.md#4-stored-runs) from yours.

## 6. Files and trust

Which file flies is a [control setup](control-setups.md) of the aircraft. A setup keeps the values of the file's `param`s that you changed for this aircraft; the file itself stays shared.

Your files live in `controllers/`, beside `hangar/`, and like it aren't part of the repository. The examples can be flown directly or copied there. Flight code is an ordinary program **with all your rights on this computer**. The viewer can only choose files that are already in that folder and never takes one over the network. Read code from others before you fly it.

## 7. ArduPilot and ROS 2

The levels, axes and signs are those of ArduPilot's custom controllers. How a C++ file gets there: [Writing controllers](../writing-controllers.md#8-to-ardupilot).

ROS 2 isn't used: it is a large installation, and its messages arrive when they arrive, so no two runs would be equal. The channels have names, fixed types and fixed rates like ROS topics. A later bridge would only have to publish them and to subscribe to `/cmd`.

## Status

| Concept | Code today | Target / open |
|---|---|---|
| Channels, three command levels, fixed rates | done (tested) | — |
| Python, JAX and C++ flight code; takeover, time limits | done (tested) | Windows: Python and C++ scripts need Linux, macOS or WSL |
| Training in the closed loop, export of a network to C++ | done for a small network (tested) | training in the viewer: not planned |
| Sensor noise, bias, delay and rates | done in [block diagrams](block-diagrams.md#5-sensors), in JAX, also for training (tested) | — |
| Varied aircraft in training | — | **open, next**. Before any flight with a real aircraft |
| ArduPilot adapters for Copter and Plane | `control/cpp/ardupilot/`: compiled for the PC and flown in ArduPilot's firmware of 29 December 2026 against our quad (`quad_angle.cpp`) and Aerosonde (`wing_hold.cpp`), switched on and off in flight | built for a flight controller board, and flown on hardware: **open** |
| ArduPilot SITL with our physics | `aircraftsim sitl` (tested with a simulated client; tried with the firmware as above) | — |
| ROS 2 bridge | — | possible later |
