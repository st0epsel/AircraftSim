"""Noisy readings of the channels: delay, update rate, bias and noise, in JAX, so that they can be
part of the training. Concept: docs/concepts/block-diagrams.md, section 5."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp

from ..fdm.rotations import euler_from_quat
from .channels import FIELDS

MAX_DELAY = 0.5  # s

#: channel -> {name of a part: (title, unit, its fields, noise, bias)}, delay [s], rate [Hz] (0:
#: every update). "angle" turns the attitude.
MODELS = {
    "rc": ({"stick": ("Sticks", "", ("roll", "pitch", "yaw", "throttle"), 0.0, 0.0)}, 0.0, 0.0),
    "imu": ({"gyro": ("Gyro", "rad/s", ("gyro",), 0.00076, 0.0087),
             "accel": ("Accelerometer", "m/s²", ("accel",), 0.011, 0.2)}, 0.002, 0.0),
    "magnetometer": ({"field": ("Field", "µT", ("field",), 0.3, 1.0)}, 0.01, 100.0),
    "gps": ({"position": ("Position", "m", ("ned",), 0.3, 1.5),
             "velocity": ("Velocity", "m/s", ("velocity",), 0.05, 0.0)}, 0.2, 5.0),
    "attitude": ({"angle": ("Angle", "rad", (), 0.003, 0.01)}, 0.0, 0.0),
    "position": ({"position": ("Position", "m", ("ned", "height"), 0.05, 0.5)}, 0.0, 0.0),
    "velocity": ({"velocity": ("Velocity", "m/s", ("ned",), 0.05, 0.05)}, 0.0, 0.0),
    "airspeed": ({"speed": ("Airspeed", "m/s", ("speed",), 0.3, 0.5)}, 0.02, 50.0),
    "battery": ({"voltage": ("Voltage", "V", ("voltage",), 0.02, 0.05),
                 "current": ("Current", "A", ("current",), 0.2, 0.3)}, 0.0, 10.0),
    "course": ({"place": ("Places", "m", ("gate", "point"), 0.0, 0.0)}, 0.0, 0.0),
    "obstacles": ({"distance": ("Distance", "m", ("distance",), 0.0, 0.0)}, 0.0, 0.0),
}  # fmt: skip
#: New blocks of these start with the true reading.
EXACT = ("rc", "course", "obstacles")


def values(name: str) -> dict:
    """The constants of a noisy reading: name -> (title, unit, default, lowest, highest)."""
    parts, delay, rate = MODELS[name]
    out = {}
    for k, (title, unit, _, noise, bias) in parts.items():
        out[f"{k}_noise"] = (f"{title}: noise σ", unit, noise, 0.0, 1e4)
        out[f"{k}_bias"] = (f"{title}: bias", unit, bias, 0.0, 1e4)
    out["delay"] = ("Delay", "s", delay, 0.0, MAX_DELAY)
    out["rate"] = ("Rate (0: every update)", "Hz", rate, 0.0, 1e4)
    return out


def read_back(buffer, newest, age):
    """A value ``age`` updates (any number) before the one at ``newest``."""
    n = buffer.shape[0]
    i = jnp.floor(age).astype(newest.dtype)
    a, b = buffer[(newest - i) % n], buffer[(newest - i - 1) % n]
    return a + (b - a) * (age - i)


def memory(name: str, key, dt: float, dtype=jnp.float32) -> dict:
    n = sum(FIELDS[name].values())
    size = math.ceil(MAX_DELAY / dt) + 2
    key, k = jax.random.split(key)
    return {"past": jnp.zeros((size, n), dtype), "k": jnp.zeros((), jnp.int32),
            "held": jnp.zeros(n, dtype), "phase": jnp.ones((), dtype), "key": key,
            "bias": jax.random.normal(k, (n,), dtype)}  # fmt: skip


def noisy(name: str, v: dict, true, mem: dict, dt):
    """The reading for the true signal (all fields in one list) and the new memory."""
    k = mem["k"]
    past = jnp.where(k == 0, jnp.broadcast_to(true, mem["past"].shape), mem["past"])
    past = past.at[k % past.shape[0]].set(true)
    late = jnp.clip(v["delay"] / dt, 0.0, past.shape[0] - 2.0)
    s = read_back(past, k, late)
    key, new = jax.random.split(mem["key"])
    nu = jax.random.normal(new, true.shape, true.dtype)
    sigma, b, at = [], [], 0
    parts = MODELS[name][0]
    for field, n in FIELDS[name].items():
        part = next((p for p, x in parts.items() if field in x[2]), None)
        zero = jnp.zeros(n, true.dtype)
        sigma.append(zero if part is None else zero + v[f"{part}_noise"])
        b.append(zero if part is None else zero + v[f"{part}_bias"])
        at += n
    s = s + jnp.concatenate(b) * mem["bias"] + jnp.concatenate(sigma) * nu
    if name == "attitude":
        half = 0.5 * (v["angle_bias"] * mem["bias"][:3] + v["angle_noise"] * nu[:3])
        q = _times(s[:4], jnp.concatenate([jnp.ones(1, s.dtype), half]))
        q = q / jnp.sqrt(jnp.sum(q * q) + 1e-12)
        s = jnp.concatenate([q, euler_from_quat(q)])
    due = mem["phase"] >= 1.0 - 1e-4
    step = jnp.where(v["rate"] > 0, v["rate"] * dt, 1.0)
    phase = jnp.minimum(jnp.where(due, mem["phase"] - 1.0, mem["phase"]) + step, 1.0 + step)
    held = jnp.where(due, s, mem["held"])
    out = held.at[-1].set(due.astype(held.dtype)) if name == "gps" else held
    return out, {**mem, "past": past, "k": k + 1, "held": held, "phase": phase, "key": key}


def _times(a, b):
    w, x, y, z = a
    r, i, j, k = b
    return jnp.stack([w * r - x * i - y * j - z * k, w * i + x * r + y * k - z * j,
                      w * j - x * k + y * r + z * i, w * k + x * j - y * i + z * r])  # fmt: skip
