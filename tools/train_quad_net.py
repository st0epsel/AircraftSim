"""Train the network of ``control/examples/quad_net.py`` in the closed loop.

The controller and the physics run together (``control.loop.rollout``); the gradient of the
flight's cost goes back through every physics step into the weights. Each update flies a batch of
short flights from random states with random stick positions; the flights get longer during the
training. Afterwards the network is checked over 6 s, and written as ``quad_net.eqx`` and as the
C++ header ``quad_net.h``.

    uv run python tools/train_quad_net.py --out controllers     # some minutes on a CPU

Simplified on purpose: exact sensors, one aircraft, no wind, no battery. See
docs/writing-controllers.md before a network of yours meets a real aircraft."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp

from aircraftsim.aircraft import quad_x250
from aircraftsim.control.export import write_header
from aircraftsim.control.loop import rollout
from aircraftsim.control.program import EXAMPLES, load_jax
from aircraftsim.fdm.rigid_body import RigidBodyState
from aircraftsim.fdm.rotations import quat_from_euler
from aircraftsim.fdm.types import Command, Environment

DT = 1 / 120  # [s] coarser than in flight (1/480): enough in the air, and four times faster
LENGTHS = ((0.0, 0.5), (0.25, 1.0), (0.55, 2.0))  # from this share of the updates: seconds


def start(vehicle, key, spread=1.0):
    """A quad somewhere in the air: tilted, turning and moving."""
    a, b, c = jax.random.split(key, 3)
    rand = lambda k, size: spread * size * jax.random.uniform(k, (3,), minval=-1, maxval=1)
    tilt = rand(a, jnp.array([0.5, 0.5, 3.1]))
    rb = RigidBodyState.make(
        pos=(0.0, 0.0, -50.0), quat=quat_from_euler(*tilt), vel=rand(b, 2.0), omega=rand(c, 2.0)
    )
    return vehicle.make_state(rb, act=jnp.full((4,), vehicle.hover_speed()))


def sticks(key, still=False):
    k1, k2 = jax.random.split(key)
    s = jax.random.uniform(k1, (4,), minval=-0.7, maxval=0.7)
    s = s.at[3].set(0.5 + 0.5 * s[3])
    s = jnp.where(jax.random.uniform(k2) < 0.3, jnp.array([0.0, 0.0, 0.0, 0.5]), s)
    s = jnp.array([0.0, 0.0, 0.0, 0.5]) if still else s
    return Command.make(roll=s[0], pitch=s[1], yaw=s[2], throttle=s[3], mode=1.0)


def cost(controller, vehicle, env, key, n):
    from aircraftsim.control.channels import unpack

    k1, k2, k3 = jax.random.split(key, 3)
    cmd = sticks(k2)
    _, (v, u) = rollout(vehicle, env, start(vehicle, k1), controller, cmd, k3, DT, n)
    x = jax.vmap(unpack)(v)
    # The place where the sticks want the quad: they command a speed in its heading.
    yaw = x.attitude.euler[:, 2]
    ahead, right = -6.0 * cmd.sticks[1], 6.0 * cmd.sticks[0]
    middle = 2 * cmd.sticks[3] - 1
    up = 3.0 * jnp.where(jnp.abs(middle) < 0.1, 0.0, middle)
    c, s = jnp.cos(yaw), jnp.sin(yaw)
    want = jnp.stack([c * ahead - s * right, s * ahead + c * right, 0 * c - up], axis=1)
    target = x.position.ned[0] + jnp.cumsum(want, axis=0) * DT
    smooth = lambda e: jnp.sqrt(1 + jnp.sum(e**2, axis=-1)) - 1
    turn = x.imu.gyro[:, 2] - 2.0 * cmd.sticks[2]
    late = jnp.linspace(0.2, 1.0, n)  # the start is random: arriving counts
    each = (
        smooth(target - x.position.ned)
        + 0.5 * smooth(want - x.velocity.ned)
        + 0.03 * jnp.sum(x.imu.gyro[:, :2] ** 2, axis=1)
        + 0.1 * turn**2
        + 0.05 * jnp.sum(u[:, :3] ** 2, axis=1)
    )
    change = jnp.sum(jnp.diff(u[:, :4], axis=0) ** 2) / n
    return jnp.mean(late * each) + 2.0 * change


def adam(grads, state, rate):
    m, v, k = state
    k = k + 1
    m = jax.tree.map(lambda a, g: 0.9 * a + 0.1 * g, m, grads)
    v = jax.tree.map(lambda a, g: 0.999 * a + 0.001 * g * g, v, grads)
    step = lambda a, b: -rate * (a / (1 - 0.9**k)) / (jnp.sqrt(b / (1 - 0.999**k)) + 1e-8)
    return jax.tree.map(step, m, v), (m, v, k)


def train(controller, updates=1500, batch=128, rate=3e-3, seed=0, report=print):
    vehicle, env = quad_x250.build(), Environment.make()
    params, static = eqx.partition(controller, eqx.is_inexact_array)

    @eqx.filter_jit
    def update(params, state, key, lr, n):
        def one(p, k):
            return cost(eqx.combine(p, static), vehicle, env, k, n)

        # One gradient per flight, each limited, so that a single wild flight can't spoil it.
        keys = jax.random.split(key, batch)
        costs, grads = jax.vmap(jax.value_and_grad(one), (None, 0))(params, keys)
        size = jnp.sqrt(
            sum(jnp.sum(g.reshape(batch, -1) ** 2, axis=1) for g in jax.tree.leaves(grads))
        )
        fine = jnp.isfinite(size) & jnp.isfinite(costs)
        share = jnp.where(fine, jnp.minimum(1.0, 1.0 / (size + 1e-9)), 0.0)
        mean = lambda g: jnp.einsum("b,b...->...", share, jnp.nan_to_num(g)) / batch
        step, state = adam(jax.tree.map(mean, grads), state, lr)
        return jax.tree.map(jnp.add, params, step), state, jnp.nanmean(costs), jnp.mean(size)

    zeros = jax.tree.map(jnp.zeros_like, params)
    state, key, t0 = (zeros, zeros, jnp.zeros(())), jax.random.PRNGKey(seed), time.time()
    for i in range(updates):
        share = i / updates
        n = round([sec for at, sec in LENGTHS if share >= at][-1] / DT)
        key, k = jax.random.split(key)
        lr = jnp.asarray(rate * 0.5 * (1 + jnp.cos(jnp.pi * share)) + 1e-5)
        params, state, c, size = update(params, state, k, lr, n)
        if i % 100 == 0 or i == updates - 1:
            text = f"{i:5d}  {n * DT:.1f} s  cost {float(c):7.3f}  gradient {float(size):8.2f}"
            report(f"{text}  {time.time() - t0:5.0f} s")
    return eqx.combine(params, static)


def check(controller, flights=64, seconds=6.0, seed=1):
    """Distance from the target and speed at the end of longer flights with centred sticks [m, m/s]:
    the median and the worst."""
    vehicle, env = quad_x250.build(), Environment.make()

    def one(key):
        k1, k2 = jax.random.split(key)
        dt = 1 / 480  # as in flight
        n = round(seconds / dt)
        still = sticks(k2, still=True)
        (s, memory), _ = rollout(vehicle, env, start(vehicle, k1), controller, still, k2, dt, n)
        return jnp.linalg.norm(memory[:3] - s.rb.pos), jnp.linalg.norm(s.rb.vel)

    gap, speed = jax.jit(jax.vmap(one))(jax.random.split(jax.random.PRNGKey(seed), flights))
    both = lambda x: (float(jnp.median(x)), float(jnp.max(x)))
    return both(gap), both(speed)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, required=True, help="folder for quad_net.eqx and .h")
    p.add_argument("--updates", type=int, default=1500)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--more", action="store_true", help="go on from the weights in the example")
    a = p.parse_args()
    controller = load_jax(EXAMPLES / "quad_net.py")
    if not a.more:
        controller = type(controller)(jax.random.PRNGKey(0))
    controller = train(controller, a.updates, a.batch, report=lambda t: print(t, flush=True))
    (gap, far), (speed, fast) = check(controller)
    print(f"after 6 s: {gap:.3f} m from the target (worst {far:.3f}), {speed:.3f} m/s ({fast:.3f})")
    a.out.mkdir(parents=True, exist_ok=True)
    eqx.tree_serialise_leaves(a.out / "quad_net.eqx", controller)
    write_header(controller.layers, a.out / "quad_net.h")


if __name__ == "__main__":
    main()
