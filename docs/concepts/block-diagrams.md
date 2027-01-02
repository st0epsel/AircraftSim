# Block diagrams

Code: [control/diagram.py](../../src/aircraftsim/control/diagram.py) (from a file to a controller), [control/blocks.py](../../src/aircraftsim/control/blocks.py) (the ready-made blocks), [control/sensors.py](../../src/aircraftsim/control/sensors.py) (noise), [control/functions.py](../../src/aircraftsim/control/functions.py) (functions of your own), [viz/static/js/diagram.js](../../src/aircraftsim/viz/static/js/diagram.js) (the canvas).

A **diagram** is a controller that is drawn: blocks with inputs on the left and outputs on the right, and lines that carry signals. Every [control setup](control-setups.md) is one. The guide for users is chapter 10 of [Writing controllers](../writing-controllers.md#10-drawing-a-controller).

## 1. Signals

A signal is a list of numbers of fixed size: a throttle has 1, body rates have 3, a quaternion 4. Units are those of the [channels](signal-channels.md), SI and radians. A signal of size 1 fits every input and counts for all elements. Otherwise the sizes have to be equal, or the block concerned is reported.

An input takes one line; an output can feed many. An input without a line has the value its block names (0, 1, or the simulator's value, section 4).

## 2. Order and time

The whole diagram runs at **one rate**, a whole fraction of the physics rate, as fast as the physics unless the file says otherwise. At each update every block is computed once, after all blocks it gets signals from. The command then stays until the next update.

**Loops** need a block that answers from its memory: *integrator* or *delay*. Their output is computed first, from what they knew at the update before; their inputs are read last. A loop without one has no order, and is reported at the blocks in it.

**Reset.** Whenever a diagram takes over, every memory starts afresh.

## 3. Blocks

| Group | Blocks |
|---|---|
| Inputs | the [channels](signal-channels.md#2-the-channels), among them magnetometer and GPS |
| Constants | constant |
| Math | gain, sum, product, divide, function (sin, abs, wrap to ±180° …), compare, switch, limit, lookup table, turn between body and world |
| Time | integrator, derivative, low-pass, delay, PID |
| Signals | join, split |
| Controllers | the built-in controller, the table *sticks to outputs*, files with flight code |
| Your functions | everything in `controllers/blocks/` |
| Outputs | motors and surfaces, torque, sticks: **exactly one** per diagram; scopes, up to 16 values; displays, up to 64 values together (section 9) |

Formulas, with `x` the input, `T` the time between updates:

- **Integrator:** the output is the memory `m`; then `m ← limit(m + x·T)`. *reset* > 0.5 sets it to the start value.
- **Low-pass:** `y ← y + (x − y)(1 − e^(−T/τ))`, starting at the first `x`.
- **Derivative:** of the low-passed input, `(y − y_before)/T`. It starts at 0.
- **PID:** `kp·e + i − kd·d`, `e` = target − value; `i ← limit(i + ki·e·T)`; `d` is the derivative of the *value*, so a jump of the target makes no spike. The sum is limited. *reset* > 0.5 clears `i`.
- **Delay:** by its time, at least one update and at most 1 s.

**The built-in controller** as a block reads the pilot's functions, body rates, attitude and velocity, and gives *all outputs* as shares of their travel. **The table** does the same from the functions alone. In the block *motors and surfaces* a line to a single output takes its place in *all*.

## 4. Files with flight code

A Python, JAX or C++ [controller](signal-channels.md) is a block, too. Every channel it reads becomes inputs, its command and its `/debug` values become outputs. **An input without a line gets the simulator's exact value**, so files work without a change. A line replaces it: *GPS → your filter → position of your controller*. The file keeps its own rate, but can't run faster than the diagram.

## 5. Sensors

The truth and its measurement are separate blocks:

- **Aircraft** gives the true state and nothing else: attitude (`quat`, and `angles` = roll, pitch, yaw), place (`ned`, `height`), `velocity`, body `rates`, specific force `accel`, `airspeed`, and the battery's `charge`, `voltage`, `current`. It has no settings.
- **A sensor** measures it: true signal in, noisy reading out. Only sensors contain a noise model. Delete the sensor and connect the line directly to get the exact value; put the same signal through two sensors to have a spare one with its own noise.

| Sensor | takes from the aircraft | gives |
|---|---|---|
| IMU | `rates`, `accel` | `gyro`, `accel` |
| Magnetometer | `quat` | `field`: the Earth's field in body axes |
| GPS | `ned`, `velocity` | `ned`, `velocity`, `fresh` |
| Attitude | `quat` | `quat`, `euler` |
| Position | `ned`, `height` | the same |
| Velocity | `velocity` | `ned` |
| Airspeed | `airspeed` | `speed` |
| Battery | `charge`, `voltage`, `current` | the same |

A sensor's input without a line takes the aircraft's true value, like every input. It can also take any other signal, for example that of a sensor before it. *Remote*, *course*, *obstacles* and *time* have no noise.

A reading is made from the true signal `s` in this order:

1. **Delay** `D` (at most 0.5 s), interpolated between updates: `s(t − D)`.
2. **Rate** `f`: a new measurement every `1/f`; in between the last one stays. GPS says with *fresh* = 1 when there is a new one.
3. **Bias and noise:** `+ b·β + σ·ν`. `β` is drawn once per flight, `ν` for every measurement, both from a standard normal distribution. For the attitude they are small rotations, so that quaternion and angles still fit together.

The defaults can be changed per diagram, and per aircraft like every constant:

| Sensor | Noise σ | Bias b | Delay | Rate | Where from |
|---|---|---|---|---|---|
| Gyro | 0.00076 rad/s | 0.0087 rad/s | 2 ms | every update | ICM-42688-P: 2.8 mdps/√Hz over 240 Hz, ±0.5 °/s |
| Accelerometer | 0.011 m/s² | 0.2 m/s² | 2 ms | every update | the same: 70 µg/√Hz over 240 Hz; ±20 mg |
| Magnetometer | 0.3 µT | 1 µT | 10 ms | 100 Hz | IST8310: resolution 0.3 µT; bias assumed (iron and currents on board) |
| GPS position | 0.3 m | 1.5 m | 0.2 s | 5 Hz | u-blox M10: 1.5 m (half of all measurements closer); split into slow and fast error, delay and rate assumed |
| GPS velocity | 0.05 m/s | 0 | 0.2 s | 5 Hz | u-blox M10: 0.05 m/s |
| Attitude | 0.003 rad | 0.01 rad | 0 | every update | assumed, for an estimator like ArduPilot's |
| Position, height | 0.05 m | 0.5 m | 0 | every update | assumed, same |
| Velocity | 0.05 m/s | 0.05 m/s | 0 | every update | assumed, same |
| Airspeed | 0.3 m/s | 0.5 m/s | 20 ms | 50 Hz | assumed |
| Battery | 0.02 V, 0.2 A | 0.05 V, 0.3 A | 0 | 10 Hz | assumed |

**Vibration isn't in it.** On a real frame it is often much larger than the sensor's own noise. The bias stays constant during a flight; real ones drift. The Earth's field is that of central Europe, (21.4, 1.2, 43.0) µT north, east, down, everywhere.

**The same seed gives the same flight.** All random numbers follow from the diagram's `seed`.

## 6. Functions of your own

Every function in a `.py` or `.cpp` file in `controllers/blocks/` is a block, unless its name begins with `_` (Python) or it is `static` (C++).

| Argument | Becomes |
|---|---|
| without a default | an input. A size can be given: `gyro: 3`, `const float gyro[3]` |
| with a number as default | a constant that can be changed in flight. Limits: `gain: (0, 5) = 1.0` |
| `dt` | the time since the last update [s] |
| `memory` | what the function returned as memory the last time. Python: `memory=<start value>`, and it returns `output, memory`. C++: `YourStruct &memory` |
| C++: `float out[3]`, `float &out` | an output |

In Python a `dict` as result gives named outputs. Python functions are tried with signals of the right size: if JAX can follow the function, it runs **inside the simulation step**, otherwise in a process of its own like C++. The canvas says which, and why.

## 7. Differentiable or not

Every diagram has a mark: *differentiable* or *not differentiable*. Both fly equally well; it only matters for training with gradients through the simulation. It is found like this:

- A block that runs outside the step (C++, Python that JAX can't follow) makes the whole not differentiable.
- Otherwise the gradients of the outputs by inputs and constants are computed at several points. An error or a value that isn't a number: not differentiable, with the block at fault.
- If the gradient of a function of yours is zero everywhere, as with rounding, the diagram is still differentiable and a note says so.

## 8. Files

`controllers/diagrams/<name>.json`, shared by all aircraft; the ones that come with the program are in `control/examples/diagrams/`. The file holds the wiring and nothing about JAX, so another program can read it, such as a later translation to C++:

```json
{"format": 1, "title": "Rate damper", "rate": 480, "seed": 0,
 "blocks": [{"id": "gain_1", "type": "gain", "title": "", "at": [320, 80], "set": {}, "values": {"gain": 0.1}}],
 "lines": [["imu_1", "gyro", "gain_1", "x"]]}
```

A line that is led around something has its points in an optional list `"routes": [["gain_1", "x", [[320, 80], [410, 80]]]]`: block and input that the line leads to, then up to 12 points. It only concerns the canvas.

Files of format 1 had sensor blocks with the choice *true* or *noisy*. They are translated when they are read: a true reading becomes a line from the aircraft, a noisy one a sensor between the two.

`set` is what changes the form of a block (number of inputs, which file), `values` are its constants. **Constants never need compiling again; `set` and lines do.** A setup of an aircraft keeps its own constants under `<block>.<name>`; those in the file are for everyone else.

**Ready-made diagrams.** *Stabilised*, *direct* and *code* aren't kept as files. They are drawn from the aircraft, and fly on the short way they always did, bit for bit as before. When one is changed, it is saved as a diagram of your own. This then runs block by block: the built-in controller's outputs go through *all outputs* and its limits once more, which changes them by less than 1 % of the travel, and only near the end stops.

**What can't fly on a real aircraft** is marked on the canvas: the block *Aircraft*, course and obstacles. Every ready-made block has a fixed size, a fixed rate, a reset and no hidden state, so that each can get a twin in C++.

**Lines on the canvas.** The dot in the middle of a line is a handle: drag it, and the line runs through that point. The handle stays, and a new one appears on each side of it, up to 12 per line. A double-click on a used handle takes it out again. Click on a line to select it; the page on the right then shows where it leads, its size and its value in flight. *Straighten* takes out all its handles. A line is removed only with *Del* while it is selected, with *Remove* on that page, or by pulling its end off the input. If the blocks at both ends are moved together, the handles go along.

## 9. Displays

A **display** block shows a signal of any size on a board at the left edge in flight. The board is only there if the diagram that flies has a display. The flight view gets narrower, so nothing is covered, and *Constants* can stay open at the right. An arrow folds the board away to a narrow strip.

| Setting | Meaning |
|---|---|
| Name, unit, decimals | how the numbers are written; they change 10 times a second so that they can be read |
| Names of the values | for example `roll, pitch, yaw`; without them the values are numbered |
| Values per second in the log | 30 to begin with; from 1 to the rate of the diagram |

Changing a setting never compiles again. The displays stand above each other as they are drawn, until one is moved by its grip. The curve button of a display switches on a curve of its last 10 s. Order and curves are saved per aircraft and per [control setup](control-setups.md#3-setups).

**What has a curve is recorded, too**, in the same file as the flight, at the display's own rate. Above 60 per second these are real samples: every physics step is available, not only the pictures. It starts and ends with the curve button, also while the board is folded away. If recording is off, nothing is saved, and the board says so. `load_signals` in [viz/recorder.py](../../src/aircraftsim/viz/recorder.py) reads the values back.

If the diagram fails and the built-in controller flies, or if no line leads to a display, it shows "–".

## 10. When something fails

A diagram with an error can be saved, but doesn't fly: the block says what is wrong, and the built-in controller flies with the pilot's sticks. The same happens when a function fails in flight, gives a value that isn't a number, or takes too long ([who flies](signal-channels.md#5-who-flies)).

## Status

| Concept | Code today | Target / open |
|---|---|---|
| Diagrams as control setups, canvas, live values | done (tested) | — |
| Functions in JAX, Python, C++ | done (tested) | — |
| The aircraft's true state and sensors as separate blocks | done (tested) | — |
| Noise, bias, delay and rate of sensors | done (tested) | vibration, drift, slowly wandering GPS: open |
| Differentiable mark | done (tested) | — |
| Lines led through handles | done (tested) | — |
| Displays, their curves and their log | done (tested) | curves on the Analyze page; displays without a diagram of your own |
| Several rates in one diagram; diagrams as blocks | — | open |
| Export to C++ for ArduPilot | — | open, prepared for (section 8) |
