"""Quad, a small neural network in JAX: it flies to a point that the sticks move.

Pitch and roll sticks command the speed forward and to the right, throttle above and below the
middle the climb, yaw the turn. The network (2 layers of 32) turns the error in place, speed,
attitude and rates into torque and throttle. It was trained in the closed loop with gradients
through the simulation by tools/train_quad_net.py, for the 250-class quad. ``quad_net.cpp`` is
the same controller with the exported weights."""

from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp

from aircraftsim.control.loop import JaxController

SPEED, CLIMB, TURN = 6.0, 3.0, 2.0  # [m/s], [m/s], [rad/s] at full stick
HOVER = 0.2857  # throttle that carries the weight
N_FEATURES, N_HIDDEN = 13, 32


class QuadNet(JaxController):
    level = "torque"
    rate = 120.0
    debug = ("position_error",)
    layers: tuple

    def __init__(self, key):
        a, b, c = jax.random.split(key, 3)
        last = eqx.nn.Linear(N_HIDDEN, 4, key=c)
        last = eqx.tree_at(lambda m: (m.weight, m.bias), last, (0.1 * last.weight, 0 * last.bias))
        hidden = eqx.nn.Linear(N_HIDDEN, N_HIDDEN, key=b)
        self.layers = (eqx.nn.Linear(N_FEATURES, N_HIDDEN, key=a), hidden, last)

    def init(self):
        """Memory: the target [m, NED], and whether it has been set."""
        return jnp.zeros(4)

    def __call__(self, memory, inputs, dt):
        rc, (q, euler) = inputs.rc, inputs.attitude
        here, v = inputs.position.ned, inputs.velocity.ned
        target = jnp.where(memory[3] > 0, memory[:3], here)
        c, s = jnp.cos(euler[2]), jnp.sin(euler[2])  # heading
        ahead, right = -SPEED * rc.pitch, SPEED * rc.roll
        middle = 2 * rc.throttle - 1
        up = CLIMB * jnp.where(jnp.abs(middle) < 0.1, 0.0, middle)
        wish = jnp.stack([c * ahead - s * right, s * ahead + c * right, -up])
        target = target + wish * dt
        # A target that is too far away waits.
        gap = target - here
        gap = gap / jnp.maximum(1.0, jnp.sqrt(gap @ gap + 1e-9) / 3.0)

        level = lambda x: jnp.stack([c * x[0] + s * x[1], c * x[1] - s * x[0], x[2]])
        w, x, y, z = q
        down = jnp.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)])
        turn = inputs.imu.gyro - TURN * rc.yaw * down
        f = jnp.concatenate([level(gap), level(wish - v) / 3.0, down, turn / 4.0, jnp.ones(1)])
        for layer in self.layers[:-1]:
            f = jnp.tanh(layer(f))
        u = jnp.tanh(self.layers[-1](f))
        command = jnp.concatenate([u[:3], (HOVER + 0.5 * u[3])[None]])
        return jnp.append(here + gap, 1.0), command, (jnp.sqrt(gap @ gap + 1e-9),)


weights = Path(__file__).with_name("quad_net.eqx")
controller = QuadNet(jax.random.PRNGKey(0))
if weights.exists():
    controller = eqx.tree_deserialise_leaves(weights, controller)
