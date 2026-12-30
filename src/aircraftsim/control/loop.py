"""The simulation with flight code in the loop: a pure JAX function for one physics step under an
external command, the channels as seen from the state, and ``rollout`` for training a
``JaxController`` with gradients through controller and physics.
Concept: docs/concepts/signal-channels.md."""

from __future__ import annotations

from typing import ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp

from ..fdm.models.airframe import all_aux
from ..fdm.rotations import euler_from_quat, quat_to_dcm
from ..fdm.types import Command, Environment, SimState
from ..fdm.vehicle import Vehicle, advance, air_data, step
from .channels import EARTH_FIELD, N_FRAME, N_IN, N_OUT, Inputs, unpack
from .node import divisor

Array = jax.Array


class Sensed(eqx.Module):
    """What a physics step leaves for the next look at the channels."""

    accel: Array  # (3,) specific force, body [m/s^2]
    battery: Array  # (3,) charge, voltage, current

    @staticmethod
    def at_rest(state: SimState, env: Environment) -> Sensed:
        """Before the first step: as in unaccelerated flight, or standing still."""
        down = jnp.stack([0.0 * env.g, 0.0 * env.g, env.g])
        return Sensed(-(quat_to_dcm(state.rb.quat).T @ down), jnp.zeros(3, state.rb.pos.dtype))


class JaxController(eqx.Module):
    """Base class of flight code in JAX, for example a neural network.

    ``level``, ``rate`` [Hz] and ``debug`` belong to the class. ``init`` gives the memory at the
    start (any pytree); ``__call__(memory, inputs, dt) -> (memory, command)`` is pure, and
    ``inputs`` has the channels: ``inputs.imu.gyro``. ``debug`` names extra values, which
    ``__call__`` then returns as a third result."""

    level: ClassVar[str] = "torque"
    rate: ClassVar[float] = 100.0
    debug: ClassVar[tuple] = ()
    outside: ClassVar[bool] = False  # it asks programs outside of JAX

    def init(self):
        return ()

    def __call__(self, memory, inputs: Inputs, dt):  # pragma: no cover - abstract
        raise NotImplementedError

    def fly(self, memory, inputs: Inputs, dt, plant):
        """What the closed loop calls. ``plant``: (vehicle, env, state, pilot's command), only for
        diagrams with the built-in controller in them."""
        return self(memory, inputs, dt)


def observe(state: SimState, sensed: Sensed, cmd: Command, env: Environment, dt, frame) -> Array:
    """The channels as one vector. ``frame``: the part of the game layer (course, obstacles)."""
    rb = state.rb
    ad = air_data(rb, env, state.gust)
    aux = all_aux(cmd.aux)
    r_bn = quat_to_dcm(rb.quat)
    vel = r_bn @ rb.vel
    v = jnp.concatenate(
        [
            jnp.stack([state.t, jnp.asarray(dt, state.t.dtype)]),
            cmd.sticks,
            jnp.stack([cmd.mode, aux[2], aux[1], aux[0]]),
            aux[3:],
            rb.omega,
            sensed.accel,
            rb.quat,
            euler_from_quat(rb.quat),
            rb.pos,
            ad.height_agl[None],
            vel,
            ad.airspeed[None],
            r_bn.T @ jnp.asarray(EARTH_FIELD, vel.dtype),
            rb.pos,
            vel,
            jnp.ones(1, vel.dtype),
            sensed.battery,
            frame,
        ]
    )
    assert v.shape == (N_IN,)
    return v


def felt(before: SimState, after: SimState, out: dict, env: Environment, dt) -> Sensed:
    """What the sensors measured over one step."""
    r0, r1 = quat_to_dcm(before.rb.quat), quat_to_dcm(after.rb.quat)
    gain = (r1 @ after.rb.vel - r0 @ before.rb.vel) / dt  # NED
    accel = r1.T @ (gain - jnp.stack([0.0 * env.g, 0.0 * env.g, env.g]))
    return Sensed(accel, out.get("battery", jnp.zeros(3, accel.dtype)))


def commanded_step(
    vehicle: Vehicle, env, state, cmd: Command, u: Array, level: str, key, dt, lock=None
):
    """One physics step under the command ``u`` of flight code. ``lock``: the mode of a built-in
    controller that has no switch. Returns state, what the sensors felt, outputs."""
    if level == "sticks":
        mode = u[4] if lock is None else lock
        flown = Command(sticks=u[:4], mode=mode, trim=cmd.trim, aux=cmd.aux)
        after, out = step(vehicle, env, state, flown, key, dt)
    else:
        if level == "torque":
            act, throttle = vehicle.from_torque(u, cmd, env, state), u[3]
            cmd = Command(sticks=u[:4], mode=cmd.mode, trim=cmd.trim, aux=cmd.aux)
        else:
            act, throttle = vehicle.from_actuators(u, cmd, env, state), cmd.sticks[3]
        # The built-in controller starts afresh when it takes over again.
        ctrl = vehicle.make_state(state.rb).ctrl
        info = {"mode": cmd.mode, "throttle": throttle}
        after, out = advance(vehicle, env, state, cmd, act, ctrl, info, key, dt)
    return after, felt(state, after, out, env, dt), out


def padded(u) -> Array:
    """A command with ``N_OUT`` values."""
    u = jnp.ravel(jnp.asarray(u))
    return jnp.concatenate([u, jnp.zeros(N_OUT - u.shape[0], u.dtype)])


def closed_step(vehicle, env, controller, every: int, dt, frame, carry, x, lock=None):
    """One physics step with the controller in the loop. It is asked every ``every``-th step."""
    s, sensed, mem, u, debug = carry
    k, cmd, key = x
    v = observe(s, sensed, cmd, env, every * dt, frame)
    due = k % every == 0

    def ask(old):
        new_mem, new_u, *more = controller.fly(
            old[0], unpack(v), every * dt, (vehicle, env, s, cmd)
        )
        if not more:
            new_debug = debug
        elif isinstance(more[0], jax.Array):
            new_debug = more[0].astype(debug.dtype)
        else:
            new_debug = jnp.stack([jnp.asarray(d, debug.dtype) for d in more[0]])
        return new_mem, padded(new_u), new_debug

    old = (mem, u, debug)
    if controller.outside:  # programs outside of JAX may only be asked when it is their turn
        mem, u, debug = jax.lax.cond(due, ask, lambda old: old, old)
    else:
        mem, u, debug = jax.tree.map(lambda a, b: jnp.where(due, a, b), ask(old), old)
    s, sensed, out = commanded_step(vehicle, env, s, cmd, u, controller.level, key, dt, lock)
    return (s, sensed, mem, u, debug), (v, u, out)


def rollout(
    vehicle: Vehicle,
    env: Environment,
    state: SimState,
    controller: JaxController,
    cmd: Command,
    key: Array,
    dt: float,
    n: int,
    frame: Array | None = None,
    memory=None,
):
    """Fly ``n`` physics steps with a controller, exactly like the live simulation does.

    ``cmd``: the pilot's command; with a leading axis of length ``n`` it may change every step.
    Returns ``(state, memory), history`` with ``history = (inputs, commands)`` at every step.
    Pure: ``jit``, ``vmap`` and ``grad`` go through controller and physics."""
    every = divisor(controller.rate, 1.0 / dt)
    frame = jnp.zeros(N_FRAME) if frame is None else frame
    memory = controller.init() if memory is None else memory
    cmds = cmd if cmd.mode.ndim else jax.tree.map(lambda x: jnp.broadcast_to(x, (n, *x.shape)), cmd)

    def body(carry, x):
        carry, (v, u, _) = closed_step(vehicle, env, controller, every, dt, frame, carry, x)
        return carry, (v, u)

    start = (
        state,
        Sensed.at_rest(state, env),
        memory,
        jnp.zeros(N_OUT),
        jnp.zeros(len(controller.debug)),
    )
    xs = (jnp.arange(n), cmds, jax.random.split(key, n))
    (state, _, memory, *_), history = jax.lax.scan(body, start, xs)
    return (state, memory), history
