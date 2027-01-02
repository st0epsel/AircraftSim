# Writing controllers

A guide from the first line of Python to code on a flight controller. What the channels mean exactly is in [Signal channels and flight code](concepts/signal-channels.md); this page is about using them.

**The route:** try the idea in Python → rewrite it in C++, the same file for simulator and microcontroller → fly it inside ArduPilot's firmware on the PC → put it on the aircraft. A neural network takes the way through JAX instead: train it, then export it to C++.

## 1. The first controller

Start the simulator, open the page *Aircraft* on the start screen, and click **Controls** below the quad, then **+ Code**, and pick a file. The examples can be flown as they are. *Copy to your files* puts one into `controllers/`, where you can change it with any editor.

This is a complete controller. Save it as `controllers/first.py`:

```python
"""Quad: the sticks command body rates, a P controller holds them."""

from aircraftsim.control import Pub, Sub, node, param

max_rate = param("max_rate", 6.0, 1, 15)  # [rad/s] at full stick
kp = param("kp", 0.08, 0, 1)


@node(rate=480)
def rates(rc=Sub("/rc"), imu=Sub("/imu"), cmd=Pub("/cmd/torque"), error=Pub("/debug/roll_error")):
    e = [
        max_rate.value * stick - rate for stick, rate in zip((rc.roll, rc.pitch, rc.yaw), imu.gyro)
    ]
    cmd.send(kp.value * e[0], kp.value * e[1], 4 * kp.value * e[2], rc.throttle)
    error.send(e[0])
```

Add it with **+ Code**, make it the default (or select it in the bar while flying), and fly. For an aircraft of yours the same list is in the editor's step *Controls*. One file can be used in the setups of many aircraft.

- `@node(rate=…)` calls the function at a fixed rate. `Sub` are the channels it reads, `Pub` those it writes.
- `param(name, value, lowest, highest)` appears as a field under *Constants*. A change acts at once, also in flight, and is kept **for this aircraft**; the file stays as it is. A value you haven't changed follows the file.
- `/debug/<name>` is drawn at the edge of the screen while you fly and stored with the flight.
- After a change in the file, a reset loads it again.
- `print()` works. The text appears under *Printed*.

**To take over,** press `O`, or give a transmitter switch the function *Own code on / off* (*Controls → Controller*). If the code fails or is too slow, you fly and a message says why.

A file with several nodes works too, for example a slow outer and a fast inner loop. They run in the order of the file and share global variables.

## 2. The same in C++

`controllers/first.cpp`:

```cpp
// Quad: the sticks command body rates, a P controller holds them.
#include "flight_code.h"
using namespace flight_code;

class First : public Controller {
    Param max_rate{"max_rate", 6.0f, 1.0f, 15.0f};  // [rad/s] at full stick
    Param kp{"kp", 0.08f, 0.0f, 1.0f};
    Debug error{"roll_error"};

public:
    void reset(const Input &) override {}

    void update(const Input &in, Output &out) override {
        error = max_rate * in.rc.roll - in.imu.gyro[0];
        const float pitch = max_rate * in.rc.pitch - in.imu.gyro[1];
        const float yaw = max_rate * in.rc.yaw - in.imu.gyro[2];
        out.torque(kp * error.value, kp * pitch, 4.0f * kp * yaw, in.rc.throttle);
    }
};
FLIGHT_CODE(First, TORQUE, 480)
```

It is compiled with `g++` when you choose it. Errors and warnings appear below the setup. A crash in your code ends only your code: it runs in a process of its own.

The last line names the class, the level and the rate. `reset()` is called before the first update and every time the code takes over again.

## 3. What you can read and write

| Python | C++ | Meaning |
|---|---|---|
| `Sub("/time")` → `time.t`, `time.dt` | `in.time.t`, `in.time.dt` | [s]; `dt` since your last update |
| `Sub("/rc")` → `rc.roll`, `rc.pitch`, `rc.yaw` | `in.rc.roll` … | −1..1: right, **nose up**, nose right |
| `rc.throttle`, `rc.mode`, `rc.arm`, `rc.flaps`, `rc.brake` | `in.rc.throttle` … | 0..1 |
| `rc.transition` | `in.rc.transition` | 0 hover, 1 wing flight |
| `rc.aux[0]` … `rc.aux[5]` | `in.rc.aux[i]` | −1..1; free channels. The setup says which transmitter channel each one is, and its name |
| `Sub("/imu")` → `imu.gyro[i]` | `in.imu.gyro[i]` | [rad/s] about forward, right, down |
| `imu.accel[i]` | `in.imu.accel[i]` | [m/s²]; **−9.81 in z at rest and level** |
| `Sub("/attitude")` → `attitude.quat`, `attitude.euler` | `in.attitude.quat`, `.euler` | body → world, w first; roll, pitch, yaw [rad] |
| `Sub("/position")` → `position.ned`, `position.height` | `in.position.ned`, `.height` | [m]; **z points down**, height up |
| `Sub("/velocity")` → `velocity.ned` | `in.velocity.ned` | [m/s]; climbing is negative z |
| `Sub("/airspeed")` → `airspeed.speed` | `in.airspeed.speed` | [m/s] |
| `Sub("/battery")` → `battery.charge`, `.voltage`, `.current` | `in.battery.charge` … | 0..1, V, A |
| `Sub("/course")` → `course.gate`, `.heading`, `.point`, `.direction` | `in.course.gate` … | next gate and course line; only here |
| `Sub("/obstacles")` → `obstacles.distance`, `.direction` | `in.obstacles.distance` … | nearest obstacle; only here |

Check `course.active` and `obstacles.active` before you use the last two. On ArduPilot they are 0.

A controller writes **one** of three levels:

| Python | C++ | Use it for |
|---|---|---|
| `Pub("/cmd/sticks")` → `send(roll, pitch, yaw, throttle, mode)` | `STICKS`, `out.sticks(…)` | navigation, height hold: the built-in controller still flies |
| `Pub("/cmd/torque")` → `send(roll, pitch, yaw, throttle)` | `TORQUE`, `out.torque(…)` | attitude and rate controllers. **The only level that runs on ArduPilot** |
| `Pub("/cmd/actuators")` → `send(m0, m1, …)` | `ACTUATORS`, `out.actuator(i, v)` | an own mixer. The order and range of the outputs are listed in the setup under *Channels* |

`throttle` at the level *torque* is a share of the largest **thrust**. The 250-class quad hovers at about 0.29.

## 4. Time

- Aircraft that can hover are simulated at 480 Hz, others at 240 Hz. Your rate is rounded to a whole fraction of that; the setup shows the real one.
- Always calculate with `dt`, never with a number typed in. ArduPilot's loop runs at 400 Hz on Copter and 50 Hz or more on Plane, and not perfectly evenly.
- The simulation waits for your code, so the same flight gives the same result every time. One update may take at most 250 ms, and all updates together at most half of the time.
- Your command acts in the same step whose measurements you read. On the aircraft it is 2 to 5 ms later, plus the gyro's filter and the ESC. **Gains at the limit of stability here are unstable there.** Leave a factor of two.

## 5. Rules for a microcontroller

The compiler can't check most of these. ArduPilot flies through a mistake with your aircraft.

1. **`float`, not `double`.** Write `0.5f` and `sinf()`, not `0.5` and `sin()`. The setup warns about the rest (`-Wdouble-promotion`).
2. **No memory from the heap:** no `new`, `std::vector` or `std::string`. Use members of a fixed size.
3. **No loop without a known end**, no waiting, no files, no `printf`. Use `Debug` to look at values.
4. **Limit every integrator**, and stop it on the ground and at the limit of the output. Otherwise it fills up while the aircraft can't follow.
5. **Take the D part from the measurement, not from the error,** and through a low-pass filter. Otherwise a stick movement gives a kick and the noise of the gyro heats the motors.
6. **`reset()` must leave nothing behind:** integrators to zero, filters to the measurement of this moment. The code takes over in mid-flight.
7. **Protect every division, root and `asinf`.** An airspeed of 0 is normal on the ground. If an output isn't a number, ArduPilot's own controller flies that step.
8. **Set every member** in the class or in `reset()`. A forgotten one is random memory on the aircraft.

## 6. Example: from the rate loop to the angle loop

The files [quad_rate.py](../src/aircraftsim/control/examples/quad_rate.py) and [quad_angle.cpp](../src/aircraftsim/control/examples/quad_angle.cpp) are the finished result. The way there, always from the inside out:

**Rate loop.** `torque = kp · (wanted rate − gyro) + ki · integral − kd · change of the gyro rate`

1. Set `ki` and `kd` to 0. Hover, move the roll stick quickly, and watch `/debug/roll_error`.
2. Double `kp` until the curve oscillates after a stick movement, then take half of it.
3. Raise `kd` slowly until overshoot disappears. Too much of it shows as a fast tremble.
4. Raise `ki` until the error returns to zero within about half a second.
5. Yaw needs a larger `kp` and no `kd`: propeller drag turns the quad much more weakly than thrust.

**Angle loop.** `wanted rate = k_angle · (wanted angle − angle)`

1. Leave the rate loop as it is. Start with `k_angle` = 3.
2. Raise it until the quad overshoots when you let go of the stick, then take two thirds. The outer loop has to stay about four times slower than the inner one.
3. No integrator here: the one in the rate loop already removes a constant disturbance.

On a fixed-wing aircraft the effect of the surfaces grows with the square of the airspeed. [wing_hold.cpp](../src/aircraftsim/control/examples/wing_hold.cpp) therefore scales its gains with `(cruise / v)²`. Set `cruise` to the cruise speed of your aircraft.

Recorded flights are in `logs/*.jsonl.gz`, up to 30 lines per second, with your values under `code` → `debug`. `load_log` in `aircraftsim.viz.recorder` reads the track, `gzip.open(path, "rt")` gives the lines themselves.

## 7. Training a neural network

A JAX controller runs inside the simulation step, so a gradient can go from the cost of a whole flight back into every weight. It has memory, and a call that turns memory and channels into new memory and a command:

```python
"""Quad: body rates from the sticks, with gains that can be trained."""

import jax.numpy as jnp

from aircraftsim.control.loop import JaxController


class Rates(JaxController):
    level = "torque"
    rate = 480.0
    debug = ("roll_error",)
    log_kp: jnp.ndarray

    def init(self):
        return jnp.zeros(3)  # memory: the integrals

    def __call__(self, memory, inputs, dt):
        rc = inputs.rc
        error = 6.0 * jnp.stack([rc.roll, rc.pitch, rc.yaw]) - inputs.imu.gyro
        memory = jnp.clip(memory + error * dt, -0.5, 0.5)
        torque = jnp.exp(self.log_kp) * error + 0.1 * memory
        return memory, jnp.append(torque, rc.throttle), (error[0],)


controller = Rates(jnp.log(jnp.array([0.02, 0.02, 0.08])))
```

The line `controller = …` makes the file one you can choose with *+ Code*. In training, the same object goes into `rollout`:

```python
import equinox as eqx
import jax
import jax.numpy as jnp

from aircraftsim.aircraft import quad_x250
from aircraftsim.control.channels import unpack
from aircraftsim.control.loop import rollout
from aircraftsim.control.program import load_jax, root
from aircraftsim.fdm.types import Command, Environment

controller = load_jax(root() / "rates.py")
quad, env, dt = quad_x250.build(), Environment.make(), 1 / 480


def cost(controller, key):
    sticks = jax.random.uniform(key, (3,), minval=-0.4, maxval=0.4)
    cmd = Command.make(roll=sticks[0], pitch=sticks[1], yaw=sticks[2], throttle=0.3)
    start = quad.hover_state(50.0)
    _, (inputs, commands) = rollout(quad, env, start, controller, cmd, key, dt, 120)
    gyro = jax.vmap(unpack)(inputs).imu.gyro  # (steps, 3)
    return jnp.mean((6.0 * sticks - gyro) ** 2)


@eqx.filter_jit
@eqx.filter_value_and_grad
def batch_cost(controller, keys):
    return jnp.mean(jax.vmap(cost, (None, 0))(controller, keys))


keys = jax.random.split(jax.random.PRNGKey(0), 16)
for i in range(20):
    c, gradient = batch_cost(controller, keys)
    controller = eqx.apply_updates(controller, jax.tree.map(lambda g: -0.1 * jnp.sign(g), gradient))
print(f"cost {c:.3f}, gains {jnp.exp(controller.log_kp)}")
```

**The full example** is a network with two layers of 32 that flies to a point which the sticks move: [quad_net.py](../src/aircraftsim/control/examples/quad_net.py), trained by [train_quad_net.py](../tools/train_quad_net.py):

```bash
uv run python tools/train_quad_net.py --out controllers    # about 9 minutes on this computer's CPU
```

It writes the weights (`quad_net.eqx`) and a C++ header (`quad_net.h`). With [quad_net.cpp](../src/aircraftsim/control/examples/quad_net.cpp) beside it, the same network runs as C++. After 6 s it was 2 cm from its target in all 64 test flights.

What made the training work, and is worth keeping for your own:

- **Start with short flights** (0.5 s), then 1 s and 2 s. Gradients through long flights grow without limit while the controller is still bad.
- **Limit the gradient of every single flight**, so that one wild flight can't spoil the update.
- **Random starts:** tilted, turning, moving. A network only knows what it has seen.
- **Costs without corners:** `sqrt(1 + e²) − 1` instead of `|e|`.
- **A cost on changes of the command.** Without it the network trembles, and real motors get hot.
- **Give errors, not absolute values,** turned into the aircraft's heading, and scaled to about −1..1.

> **The trained network has only seen exact sensors, one weight and no delay.** Don't fly it on a real aircraft. Noise, delay and varied aircraft in training are the next step ([Status](concepts/signal-channels.md#status)).

Your own network: `write_header(layers, "my_net.h")` from `aircraftsim.control.export` writes `equinox` layers with `tanh` between them. In C++, `my_net::forward(in, out)` calculates it without a heap.

## 8. To ArduPilot

ArduPilot has a place for custom controllers, in Copter and in Plane. Your code replaces **the rate and attitude controller** there. Estimation, modes, failsafes and throttle remain ArduPilot's. A transmitter switch changes between your code and ArduPilot's in flight.

You need a file with the level `TORQUE`, a flight controller with enough free flash (the build says if it doesn't fit), and ArduPilot's source on your PC.

### 8.1 Put your file into the firmware

```bash
git clone --recurse-submodules https://github.com/ArduPilot/ardupilot ~/ardupilot
python3 src/aircraftsim/control/cpp/ardupilot/install.py ~/ardupilot controllers/first.cpp --show
python3 src/aircraftsim/control/cpp/ardupilot/install.py ~/ardupilot controllers/first.cpp
```

`--show` lists every line that would be added to ArduPilot's files. Run the command again after each change of your file. ArduPilot's tools for building are installed by its own script, see [its documentation](https://ardupilot.org/dev/docs/building-setup-linux.html).

| Parameter, Copter | Plane | Meaning |
|---|---|---|
| `CC_TYPE` = 3 | `CP_TYPE` = 3 | use the flight code. Restart afterwards |
| `CC_AXIS_MASK` | `CP_MASK` | which axes it flies: 1 roll + 2 pitch + 4 yaw. **Begin with 1** |
| `RC7_OPTION` = 109 | the same | the switch on channel 7 turns it on. Any free channel works |
| `CC3_SRC` | `CP3_SRC` | 0: `rc` are the pilot's sticks. 1: `rc` are the angles ArduPilot wants, so the code works in every mode, also in missions |
| `CC3_ANGLE` | `CP3_ANGLE` | with `SRC` 1: the angle that counts as full stick. Set it to your own `max_angle` |
| `CC3_P1` … `P16` | `CP3_P1` … | your `Param`s in the order of the file |

With `CC3_SRC` 1 on Copter, leave yaw to ArduPilot (mask 3).

### 8.2 First on the PC (SITL)

ArduPilot's real firmware runs as a program and flies our aircraft. In two terminals:

```bash
uv run aircraftsim sitl --vehicle quad_x250
```

```bash
cd ~/ardupilot && Tools/autotest/sim_vehicle.py -v ArduCopter --model JSON:127.0.0.1 --console --map
```

Watch it in the browser as usual. Sticks and switches go to ArduPilot as channels 1 to 8: roll, pitch, throttle, yaw, mode, –, *own code*, arm. `aircraftsim sitl` prints the parameters the aircraft needs. For the 250-class quad, lower ArduPilot's own rate gains as well, or it oscillates: `ATC_RAT_RLL_P`, `_I` and `ATC_RAT_PIT_P`, `_I` = 0.06, `_D` = 0.001.

An aircraft with a wing and lifting motors flies as ArduPilot's *QuadPlane*, with `-v ArduPlane` and the `Q_` parameters that `aircraftsim sitl` prints.

Test here: switch your code on and off while hovering, while turning, and with the stick held. Nothing should jump.

### 8.3 On the aircraft

**Propellers off** until step 4.

1. Build for your board with `./waf configure --board <name> --enable-COPTER_CUSTOM_CONTROL` (Plane: `--enable-PLANE_CUSTOM_CONTROL`), then `./waf copter`. Load it, and set up and calibrate the aircraft as usual.
2. **Fly and tune it with ArduPilot's own controller first.** It is your way out if yours fails.
3. Without propellers: set `CC_TYPE` 3 and the switch, arm, switch your code on. Tilt the aircraft by hand to the right: the **right** motors must speed up. Nose down: the **front** ones. On a plane the surfaces must move against the tilt. Move every stick and compare the direction with ArduPilot's own controller.
4. First flight with propellers: calm air, open field, `CC_AXIS_MASK` 1, gains at half of what works here. Take off with ArduPilot's controller, climb to a safe height, switch yours on for two seconds, switch it off. Keep a finger on the switch.
5. Look at the log before you go on. Then longer, then pitch, then yaw.

In Copter, switch to ArduPilot's own controller before landing. In Plane the flight code never flies in Manual, Stabilize, Training, Acro and QAcro.

**Licence.** ArduPilot is under the GPLv3. For your own flights this has no consequence. If you give the firmware to others, you must offer them its source, including your controller.

### 8.4 What differs on the aircraft

| Here | On the aircraft |
|---|---|
| exact measurements | noise, bias, vibration, and an estimator that can be wrong |
| command acts at once | 2 to 5 ms later, plus filter and ESC |
| `height` above the ground below | above the place of arming |
| `airspeed` always there | without a sensor only an estimate |
| thrust known | falls with the battery's voltage; ArduPilot corrects a part of it |
| two axes at the limit: collective thrust is shifted | ArduPilot gives up yaw first |

## 9. When it doesn't work

| What you see | Usual reason |
|---|---|
| The quad flips at once | wrong sign: positive is right, nose up, nose right |
| It climbs or falls although the stick is still | throttle is a share of the thrust, and hover isn't at 0.5 |
| The height controller does the opposite | z points down in `position.ned` and `velocity.ned` |
| A slow, growing oscillation | too much `ki`, or an outer loop as fast as the inner one |
| A fast tremble | too much `kd`, or no filter on it |
| It jumps when switched on | `reset()` leaves an old integral or filter value |
| "too slow" | in Python: fewer nodes, a lower rate, or C++ |
| Flies here, not in ArduPilot | `dt` typed in as a number, `CC3_ANGLE` unlike `max_angle`, or the axis isn't in the mask |

## 10. Drawing a controller

Every control setup is a **block diagram**: signals come in on the left, blocks change them, one output block on the right moves the aircraft. The three ready-made kinds are diagrams too, so the quickest start is to look at one: editor → step *Controls* → choose a setup → **Open the diagram**. The exact rules are in [Block diagrams](concepts/block-diagrams.md).

### 10.1 The first one

1. *Controls* → **+ Own diagram** → *New one* (the built-in controller as a start) or an example: *Quad, rates (Acro)*, *Wing leveller*.
2. **Open the diagram.** Drag a block from the list on the left, or double-click on the canvas and type its name. Pull a line from an output, on the right side of a block, to an input, on the left side of another. A click on a line selects it; *Del* or *Remove* on the right takes it away. Drag the dot in its middle to lead it around other blocks: each dot you use gets a new one on both sides, up to 12, and a double-click takes a dot out again.
3. A click on a block shows its settings and constants on the right. Problems appear at the top; a click on them leads to the block.
4. **Save and fly it.** The first time takes a few seconds, because the diagram is compiled. In flight the numbers on the lines are the current values. A *Scope* block draws a curve of its signal.

Changing a ready-made setup saves it as a diagram of your own. Diagrams are files in `controllers/diagrams/`, and several aircraft can fly the same one. Constants on the canvas hold for all of them; values under *Constants* in flight hold for one aircraft only.

An aircraft can have as many as you like, for example a gentle and an aggressive one. Change between them in the bar at the top, with `N`, or with a transmitter switch.

### 10.2 The aircraft and its sensors

The block **Aircraft** gives the exact state of the aircraft: attitude, place, velocity, body rates, airspeed, battery. A **sensor** block (*IMU*, *GPS*, *Airspeed*, …) measures it: pull lines from the aircraft to the sensor, and from the sensor to your controller. A click on a sensor shows its noise, bias, delay and rate, with standard values from data sheets of common sensors; change them for this diagram there. To see how much the noise matters, pull the line past the sensor. The same *seed* gives the same noise in every flight, so two controllers can be compared fairly.

### 10.3 Your code in between

A file with flight code is a block: every channel it reads is an input, every command an output. An input without a line gets the simulator's exact value. So for a controller that shall fly with filtered GPS: *GPS* → your filter → `position.ned` of your file → output block.

Small functions of your own are blocks as well. Put a file into `controllers/blocks/`; every function in it appears in the list under *Your functions*. **+ JAX**, **+ Python** and **+ C++** there create a template for a filter with a memory, ready for you to fill. After a change press *Look again*.

```python
import jax.numpy as jnp


def soft_centre(stick, softness: (0, 1) = 0.4):
    """Less effect around the middle of the stick, full effect at the end."""
    return (1 - softness) * stick + softness * stick**3


def tilt(quat: 4):
    """Angle between the aircraft's vertical axis and the world's [rad]."""
    w, x, y, z = quat
    return jnp.arctan2(
        jnp.sqrt(4 * ((x * z + w * y) ** 2 + (y * z - w * x) ** 2) + 1e-12), 1 - 2 * (x * x + y * y)
    )
```

- `quat: 4` is an input with four values; an input without a number takes whatever comes.
- `softness: (0, 1) = 0.4` is a constant with its limits. It appears on the canvas and in flight.
- `dt` as an argument is the time since the last update. `memory=...` is what the function returned as its memory the last time: `return output, memory`.
- In C++: `void name(const float in[3], float dt, float out[3])`; constants and memory are explained in the template.

### 10.4 Differentiable or not

The canvas and the list of setups say whether a diagram is **differentiable**. This matters only for training with gradients (section 7), not for flying. A click shows which blocks are the reason. C++ never is; a Python function is if JAX can run it, which is tried out. For training, `aircraftsim.control.diagram.controller("own/my_diagram", vehicle, hz)` gives a `JaxController` for `rollout`; its constants are in `.values`.

### 10.5 Watching and recording values

Put a **Display** block (group *Outputs*) into the diagram and lead a line to it. In flight its numbers stand on a board at the left. Give it a name, a unit and, for several values, names such as `roll, pitch, yaw`. On the board you can sort the displays with their grips ≡ and switch on a curve of the last 10 s. This is kept for each aircraft and control setup.

While its curve is on, a display is also recorded in the flight's file, with 30 values per second unless the block says otherwise. Read them in Python:

```python
from aircraftsim.viz.recorder import load_signals


def turn_rate(path, display="display_1"):
    """Largest value of one display in a recorded flight, and when it was."""
    s = load_signals(path)[display]  # s["title"], s["unit"], s["names"], s["rate"]
    size = abs(s["x"]).max(axis=1)  # s["x"]: one row per time in s["t"]
    return s["t"][size.argmax()], size.max()
```

The name in brackets is the block's id, which stays the same when you change its title. `load_signals(path).keys()` lists them.

### 10.6 Later on a real aircraft

There is no export to C++ yet. If you want to fly a diagram for real one day, avoid the blocks with a yellow mark (aircraft, course, obstacles) and keep your own functions free of heap and hidden state (section 5).
