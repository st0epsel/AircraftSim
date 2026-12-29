"""What a controller design does in hover: step responses of the simulation model, margins of
the rate loops, damping of the closed loop; and suggested values.

Everything is measured on the real model (``fdm/models/``) in hover. The aircraft and the
gains are arguments of the compiled functions, so after the first call a changed value costs a few
milliseconds. Concept: docs/concepts/rotors-and-propellers.md, section 6."""

from __future__ import annotations

import dataclasses
import math
from functools import lru_cache

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree

from ..fdm.models.airframe import Airframe
from ..fdm.models.multirotor import Multirotor, rate_curve
from ..fdm.types import Command, Environment
from ..fdm.vehicle import Vehicle, step
from .controllers import Design, gains

DT = 1 / 480  # physics rate of the quads
AXES = ("roll", "pitch", "yaw")
T_MAX = 2.5  # [s] longest response
SMALL_RATE, SMALL_TILT = 60.0, 10.0  # [deg/s], [deg]
PHASE, GAIN = 60.0, 2.5  # margins of suggested values
PHASE_TILT = 65.0
KEY = jax.random.PRNGKey(0)
OMEGA = np.geomspace(0.5, np.pi / DT, 900)  # [rad/s] up to half the physics rate


# --------------------------------------------------------------------------- simulation
Hovering = Multirotor | Airframe


def with_gains(v: Hovering, g) -> Hovering:
    return v.with_gains(g) if isinstance(v, Airframe) else dataclasses.replace(v, gains=g)


def neutral(v: Hovering) -> Hovering:
    """Without the static values that would make the compiler start again for every quad, and with
    the pilot's mode switch."""
    if isinstance(v, Airframe):
        law = dataclasses.replace(v.law, direct=0 * v.law.direct, lock=0 * v.law.lock - 1)
        return dataclasses.replace(v, name="", law=law)
    return dataclasses.replace(v, name="", mode_lock=None)


def _tops(v: Hovering):
    """Largest thrust of each motor [N]; 0 for those that don't lift."""
    if isinstance(v, Airframe):
        return v.top * v.lift
    return jnp.full(v.n_act, v.gains.thrust_max_est / v.n_act)


@eqx.filter_jit
def _fly(v: Hovering, sticks, mode):
    """Flights under constant sticks from hover: rates, tilt, command and motor output."""
    env, s0 = Environment.make(), v.hover_state(1000.0)
    tops = jnp.maximum(_tops(v), 1e-3)

    def one(stick, m):
        cmd = Command.make(mode=0.0, throttle=0.0)
        throttle = v.hover_throttle()
        cmd = eqx.tree_at(lambda c: (c.sticks, c.mode), cmd, (jnp.append(stick, throttle), m))

        def body(s, _):
            s2, out = step(v, env, s, cmd, KEY, DT)
            y = (s2.rb.omega, out["euler"], out["rates_des"], out["rotor_thrust_cmd"] / tops)
            return s2, y

        return jax.lax.scan(body, s0, None, length=int(T_MAX / DT))[1]

    return jax.vmap(one)(sticks, mode)


class _Cut(Vehicle):
    """The quad with its rate loop cut: the controller sees ``seen`` instead of its gyro."""

    quad: Hovering
    seen: jax.Array

    def controller(self, s, cmd, dt):
        return self.quad.controller(eqx.tree_at(lambda x: x.rb.omega, s, self.seen), cmd, dt)

    def dynamics(self, *args):
        return self.quad.dynamics(*args)


def _entries(v: Hovering, leaves) -> np.ndarray:
    """Which entries of the flat state belong to some parts of it."""
    none = jax.tree.map(jnp.zeros_like, v.hover_state(1000.0))
    marked = eqx.tree_at(leaves, none, replace_fn=jnp.ones_like)
    if isinstance(v, Airframe) and v.prop.battery is not None:  # the charge only falls
        marked = eqx.tree_at(lambda s: s.ext, marked, marked.ext.at[-1].set(0.0))
    return np.asarray(ravel_pytree(marked)[0]) > 0


# Around hover in Acro mode, attitude and position don't act back on these. Left in, their chain
# of integrators would only add rounding errors.
RATES = lambda s: (s.rb.omega, s.act, s.ctrl, s.ext)


@eqx.filter_jit
def _linear(v: Hovering):
    """One physics step in hover and Acro mode with the rate loop cut, linearised:
    x+ = A x + B seen + C sticks. With the loop closed, ``seen`` is the body rate."""
    env, s0 = Environment.make(), v.hover_state(1000.0)
    x0, unravel = ravel_pytree(s0)
    cmd = Command.make(throttle=0.0, mode=0.0)
    level = jnp.append(jnp.zeros(3), v.hover_throttle())

    def f(x, seen, sticks):
        c = eqx.tree_at(lambda c: c.sticks, cmd, sticks)
        return ravel_pytree(step(_Cut(v, seen), env, unravel(x), c, KEY, DT)[0])[0]

    return jax.jacfwd(f, (0, 1, 2))(x0, jnp.zeros(3), level)


def _closed(d: Design, v: Hovering) -> dict:
    """Damping in Acro and in Angle mode. Angle mode is closed here instead of linearised: its
    tilt error is smoothed at zero, so the derivative there says nothing."""
    keep = _entries(v, RATES)
    a, seen, sticks = (np.asarray(m, float)[keep] for m in _linear(v))
    c = np.eye(keep.sum())[_entries(v, lambda s: s.rb.omega)[keep]]  # body rates from the state
    a = a[:, keep] + seen @ c
    b = sticks[:, :2] / np.radians(d.rate_center[:2])  # state per rate setpoint, roll and pitch
    c = c[:2]
    # Setpoint = -level * tilt, and the tilt follows from the mean rate during the step.
    half = 0.5 * DT * c
    outer = np.block([
        [np.eye(2) - d.level * half @ b, half @ (np.eye(len(a)) + a)],
        [-d.level * b, a],
    ])  # fmt: skip
    return {"acro": _damping(a), "angle": _damping(outer)}


# ---------------------------------------------------------------------- frequency response
@lru_cache(maxsize=16)
def _plant(v: ById) -> np.ndarray:
    """Body rate per commanded angular acceleration, for the three axes over ``OMEGA``.
    ``v`` is hashed by identity: the vehicle of a registry entry stays the same object."""
    g = v.v.gains
    unit = dataclasses.replace(g, kp=jnp.ones_like(g.kp), ki=0 * g.ki, kd=0 * g.kd)
    a, b, _ = (np.asarray(m, float) for m in _linear(with_gains(v.v, unit)))
    keep = _entries(v.v, RATES)
    a, b = a[np.ix_(keep, keep)], b[keep]
    z = np.exp(1j * OMEGA * DT)[:, None, None]
    x = np.linalg.solve(z * np.eye(len(a)) - a, np.broadcast_to(b, (len(OMEGA), *b.shape)))
    # (frequency, body rate, seen rate); the controller subtracts what it sees
    y = x[:, _entries(v.v, lambda s: s.rb.omega)[keep], :]
    return -np.stack([y[:, k, k] for k in range(3)])


class ById:
    """Makes a vehicle usable as the key of a cache."""

    def __init__(self, v: Hovering):
        self.v = v

    def __eq__(self, other):
        return isinstance(other, ById) and other.v is self.v

    def __hash__(self):
        return id(self.v)


@lru_cache(maxsize=16)
def _neutral(v: ById) -> Hovering:
    return neutral(v.v)


def _still(v: Hovering) -> Hovering:
    """``neutral``, the same object every time, for the caches."""
    return _neutral(ById(v))


def plant(v: Hovering) -> np.ndarray:
    return _plant(ById(v))


def pid(p: float, i: float, d: float, d_tau: float) -> np.ndarray:
    """The rate controller over ``OMEGA``, exactly as discretised in the model."""
    z = np.exp(1j * OMEGA * DT)
    a = math.exp(-DT / d_tau)
    return p + i * DT * z / (z - 1) + d / d_tau * (z - 1) / (z - a)


def margins(loop: np.ndarray) -> dict:
    """Crossover [rad/s], phase margin [deg] and gain margin of an open loop over ``OMEGA``."""
    mag, phase = np.abs(loop), np.unwrap(np.angle(loop))
    phase -= 2 * np.pi * np.round((phase[0] + np.pi / 2) / (2 * np.pi))  # starts at -90 or -180 deg
    log_w = np.log(OMEGA)
    out = {"crossover": None, "phase": None, "gain": None}
    down = np.flatnonzero((mag[:-1] >= 1) & (mag[1:] < 1))
    if len(down):  # the margin that is smallest, if it crosses more than once
        found = []
        for k in down:
            f = np.log(mag[k]) / np.log(mag[k] / mag[k + 1])
            at = lambda y: y[k] + f * (y[k + 1] - y[k])  # noqa: B023
            found.append((math.degrees(at(phase)) + 180, math.exp(at(log_w))))
        out["phase"], out["crossover"] = min(found)
    under = np.flatnonzero((phase[:-1] > -np.pi) & (phase[1:] <= -np.pi))
    if len(under):
        k = under[0]
        f = (phase[k] + np.pi) / (phase[k] - phase[k + 1])
        out["gain"] = float(1 / np.exp(np.log(mag[k]) + f * np.log(mag[k + 1] / mag[k])))
    elif loop[-1].real < 0:  # turning over from step to step is the last way to oscillate
        out["gain"] = float(1 / abs(loop[-1]))
    return {k: None if x is None else float(x) for k, x in out.items()}


def _damping(a: np.ndarray) -> dict:
    """Least damped oscillation of a closed loop, and whether everything settles."""
    poles = np.linalg.eigvals(a).astype(complex)
    s = np.log(poles[np.abs(poles) > 1e-6]) / DT  # the others are gone after one step
    turning = s[s.imag > 1e-3 * np.abs(s)]
    worst = min(turning, key=lambda x: -x.real / abs(x), default=None)
    return {
        "stable": bool(np.all(s.real < 0)),
        "damping": 1.0 if worst is None else float(-worst.real / abs(worst)),
        "frequency": None if worst is None else float(abs(worst) / (2 * np.pi)),
    }


# -------------------------------------------------------------------------------- analysis
def _stick_for(d: Design, axis: int, rate: float) -> float:
    s = np.linspace(0, 1, 2001)
    c, m = d.rate_center[axis], d.rate_max[axis]
    return float(np.interp(rate, np.asarray(rate_curve(s, c, m)), s))


def _metrics(t: np.ndarray, y: np.ndarray, goal: float) -> dict:
    """Rise time (10 to 90 %) [s] and overshoot [%]."""

    def first(level):
        k = int(np.argmax(y >= level * goal))
        if y[k] < level * goal:
            return None
        if k == 0:
            return t[0]
        return t[k - 1] + (level * goal - y[k - 1]) / (y[k] - y[k - 1]) * (t[k] - t[k - 1])

    lo, hi = first(0.1), first(0.9)
    return {
        "rise": float(hi - lo) if lo is not None and hi is not None else None,
        "overshoot": float(max(0.0, 100 * (y.max() / goal - 1))),
    }


def _responses(d: Design, v: Hovering) -> dict:
    sticks, modes, goals = [], [], []
    for full in (False, True):
        for k in range(3):
            goal = d.rate_max[k] if full else min(SMALL_RATE, 0.5 * d.rate_max[k])
            sticks.append(np.eye(3)[k] * (1.0 if full else _stick_for(d, k, goal)))
            modes.append(0.0)
            goals.append(goal)
        goal = d.tilt if full else min(SMALL_TILT, 0.5 * d.tilt)
        sticks.append(np.eye(3)[0] * goal / d.tilt)
        modes.append(1.0)
        goals.append(goal)
    dtype = v.mass.dtype
    omega, euler, _, motors = (
        np.asarray(x, float) for x in _fly(v, jnp.asarray(sticks, dtype), jnp.asarray(modes, dtype))
    )
    motors = motors[..., np.asarray(_tops(v)) > 0]
    lag = float(v.motor_tau)  # slow motors, slow answers
    t_rate, t_tilt = np.clip(25 * lag, 0.6, 1.5), np.clip(50 * lag, 1.2, T_MAX)
    out = {}
    for n, (size, k) in enumerate((s, k) for s in ("small", "full") for k in (*AXES, "tilt")):
        tilt = k == "tilt"
        y = np.degrees(euler[n, :, 0] if tilt else omega[n, :, AXES.index(k)])
        count = int((t_tilt if tilt else t_rate) / DT)
        t = np.arange(1, count + 1) * DT
        y, m = y[:count], motors[n, :count]
        m_hi, m_lo, every = m.max(1), m.min(1), max(1, count // 120)
        out.setdefault(size, {})[k] = {
            "t": [0.0, *np.round(t[::every], 4).tolist()],
            "y": [0.0, *np.round(y[::every], 3).tolist()],
            "high": np.round([m_hi[0], *m_hi[::every]], 4).tolist(),
            "low": np.round([m_lo[0], *m_lo[::every]], 4).tolist(),
            "goal": goals[n],
            "at_limit": float(np.sum(m_hi > 0.97) * DT),  # [s] a motor has nothing left
            **_metrics(t, y, goals[n]),
        }
    return out


def analyse(d: Design, vehicle: Hovering) -> dict:
    """All the designer shows about a design on a quad."""
    vehicle = _still(vehicle)
    v = with_gains(vehicle, gains(d, vehicle.gains))
    g = plant(vehicle)
    loops = {a: margins(pid(d.p[k], d.i[k], d.d[k], d.d_tau) * g[k]) for k, a in enumerate(AXES)}
    out = {
        "loops": loops,
        "closed": _closed(d, v),
        "responses": _responses(d, v),
        "motor_lag": float(vehicle.motor_tau),
        "hover": float(vehicle.hover_throttle()),
    }
    return out | {"warnings": warnings(d, out)}


def warnings(d: Design, r: dict) -> list[str]:
    out = []
    acro, angle = r["closed"]["acro"], r["closed"]["angle"]
    if not acro["stable"]:
        return ["The rate loop is unstable: the quad will shake and tumble. Lower P or D."]
    for axes in (("roll", "pitch"), ("yaw",)):
        for a in axes:
            m = r["loops"][a]
            name = "roll and pitch" if d.linked and a == "roll" else a
            if m["crossover"] is None:
                out.append(f"The {name} loop does almost nothing: P is very low.")
            elif m["phase"] < 35 or (m["gain"] or 9) < 1.6:
                out.append(f"Little margin on {name}: it will ring. Lower P, or add some D.")
            else:
                continue
            if d.linked:
                break
    if d.mode != "acro":
        if not angle["stable"]:
            out.append("Angle mode is unstable: lower the angle strength.")
        elif angle["damping"] < 0.4 and acro["damping"] >= 0.4:
            out.append("Angle mode swings: lower the angle strength, or raise P.")
    for a in AXES:
        if (t := r["responses"]["full"][a]["at_limit"]) > 0.15:
            out.append(f"Full {a} stick: a motor is at its limit for {t:.2f} s.")
    return out


# ------------------------------------------------------------------------------ suggestion
def _axis(g: np.ndarray, wc: float, d_tau: float, with_d: bool):
    """P, I, D for a crossover, with the smallest D that keeps the phase margin; and margins."""
    for ratio in np.linspace(0, 0.12, 49) if with_d else (0.0,):  # D / P [s]
        c = pid(1.0, wc / 15, ratio, d_tau)
        p = 1 / math.exp(np.interp(math.log(wc), np.log(OMEGA), np.log(np.abs(c * g))))
        m = margins(p * c * g)
        if m["phase"] is not None and m["phase"] >= PHASE:
            break
    return (p, p * wc / 15, p * ratio), m


def _fastest(g, wc: float, d_tau: float, with_d: bool):
    """Lower the crossover until both margins are there."""
    for _ in range(60):
        k, m = _axis(g, wc, d_tau, with_d)
        if (m["phase"] or 0) >= PHASE and (m["gain"] or 99) >= GAIN:
            break
        wc *= 0.95
    return k, wc


def _yaw(g, w: float, tau: float, d_tau: float):
    """The reaction to the rotors' own spin-up answers at once and hides the slow drag torque
    behind it. So P is set as if there were only the motor lag, with a stronger I."""
    for _ in range(60):
        p = w * math.hypot(1.0, w * tau)
        m = margins(pid(p, p * w / 5, 0.0, d_tau) * g)
        if (m["phase"] or 0) >= PHASE and (m["gain"] or 99) >= GAIN:
            break
        w *= 0.95
    return p, p * w / 5, 0.0


def suggest(d: Design, vehicle: Hovering, quickness: float) -> Design:
    """New P, I, D and angle strength. ``quickness`` from 0 (gentle) to 1 (quick)."""
    q = min(1.0, max(0.0, quickness))
    tau, g = float(vehicle.motor_tau), plant(_still(vehicle))
    want = 0.25 * 4**q / tau
    roll, w_roll = _fastest(g[0], want, d.d_tau, True)
    pitch, w_pitch = (roll, w_roll) if d.linked else _fastest(g[1], want, d.d_tau, True)
    yaw = _yaw(g[2], 0.6 * w_roll, tau, d.d_tau)
    # Angle strength: the outer loop is k/s times the closed rate loop.
    z = np.exp(1j * OMEGA * DT)
    level = 0.6 * min(w_roll, w_pitch)
    for _ in range(60):
        phase = []
        for k, x in ((0, roll), (1, pitch)):
            rate = pid(*x, d.d_tau) * g[k]
            c = pid(x[0], x[1], 0.0, d.d_tau) * g[k]  # D acts on the measurement only
            m = margins(level * DT / (z - 1) * c / (1 + rate))
            phase.append(m["phase"] if m["phase"] is not None else 0.0)
        if min(phase) >= PHASE_TILT:
            break
        level *= 0.95
    pack = lambda n: tuple(_round(x[n]) for x in (roll, pitch, yaw))
    return d.model_copy(update={"p": pack(0), "i": pack(1), "d": pack(2), "level": _round(level)})


def _round(x: float) -> float:
    """Three digits are plenty."""
    return float(f"{x:.3g}")
