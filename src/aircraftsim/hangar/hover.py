"""Which motors carry an aircraft in hover, and how lift and torques are shared among them
(docs/concepts/control-setups.md, sections 1 and 5). Plain geometry, NumPy."""

from __future__ import annotations

import math

import numpy as np

from .spec import Part, Spec

STEEP = math.cos(math.radians(45))  # a motor lifts, or drives forwards, within this angle
REACH = math.radians(20)  # how far tilt servos turn for control, against a motor's full thrust


def thrusters(spec: Spec) -> list[Part]:
    return spec.of("motor") or spec.of("thruster")


def turned(v, axis, rad: float) -> np.ndarray:
    """A vector turned about an axis (right-handed)."""
    v, axis = np.asarray(v, float), np.asarray(axis, float) / np.linalg.norm(axis)
    c, s = math.cos(rad), math.sin(rad)
    return c * v + s * np.cross(axis, v) + (1 - c) * (v @ axis) * axis


def servos(spec: Spec) -> list[Part]:
    """The mounts that have a servo of their own: one output each."""
    return [p for p in spec.of("tilt") if p.follows is None]


def mount_of(spec: Spec, p) -> Part | None:
    return next((m for m in spec.of("tilt") if m.id == p.mount), None) if p.mount else None


def leader(spec: Spec, m: Part) -> Part:
    return next(x for x in spec.of("tilt") if x.id == m.follows) if m.follows else m


def best_angle(spec: Spec, servo: Part, aim) -> float:
    """Angle [rad] within the end stops at which the mount's motors push most in a direction."""
    low, high = math.radians(servo.low), math.radians(servo.high)
    ms = [p for p in thrusters(spec) if (m := mount_of(spec, p)) and leader(spec, m) is servo]
    if not ms:
        return min(max(0.0, low), high)
    a = b = 0.0  # the push is a cos(x) + b sin(x) + constant
    for p in ms:
        n = np.asarray(mount_of(spec, p).turns, float)
        n, v = n / np.linalg.norm(n), np.asarray(p.axis, float)
        a += v @ aim - (v @ n) * (n @ aim)
        b += np.cross(n, v) @ aim
    top = math.atan2(b, a)
    push = lambda x: a * math.cos(x) + b * math.sin(x)
    inside = [x for x in (top - 2 * math.pi, top, top + 2 * math.pi) if low <= x <= high]
    return round(float(max([*inside, low, high], key=push)), 6)


def tilts(spec: Spec) -> dict:
    """Of every servo its angles in hover and in wing flight [rad]."""
    found = servos(spec)
    return {
        "hover": np.array([best_angle(spec, m, np.array([0, 0, -1.0])) for m in found]),
        "wing": np.array([best_angle(spec, m, np.array([1.0, 0, 0])) for m in found]),
        "low": np.radians([m.low for m in found]),
        "high": np.radians([m.high for m in found]),
    }


def at_angles(spec: Spec, angles) -> tuple[np.ndarray, np.ndarray]:
    """Hubs and thrust directions of all motors with the servos at these angles [rad]."""
    ids = [m.id for m in servos(spec)]
    pos, axis = [], []
    for p in thrusters(spec):
        h, a = p.hub(), p.axis
        if m := mount_of(spec, p):
            x = float(angles[ids.index(leader(spec, m).id)])
            pivot = np.array(m.pos)
            h, a = pivot + turned(h - pivot, m.turns, x), turned(a, m.turns, x)
        pos.append(h)
        axis.append(a)
    return np.array(pos).reshape(-1, 3), np.array(axis).reshape(-1, 3)


def lifting(spec: Spec) -> np.ndarray:
    """Which motors point up in hover."""
    return at_angles(spec, tilts(spec)["hover"])[1][:, 2] < -STEEP


def forward(spec: Spec) -> np.ndarray:
    """Which motors point ahead in wing flight."""
    return at_angles(spec, tilts(spec)["wing"])[1][:, 0] > STEEP


def effect(spec: Spec, center, ratio, load) -> np.ndarray:
    """(4, motors + servos): lift [N] and roll, pitch, yaw moments [N m] per newton of thrust and
    per radian of a servo. ``ratio``: torque over thrust of each propeller [m]; ``load``: thrust
    of each motor in hover [N], which the servos turn."""
    t, up = tilts(spec), lifting(spec)
    spin = np.array([-1.0 if p.reverse else 1.0 for p in thrusters(spec)])

    def wrench(angles):
        pos, axis = at_angles(spec, angles)
        m = np.cross(pos - center, axis) - (spin * ratio)[:, None] * axis
        return np.concatenate([-axis[:, 2:], m], 1).T * up

    out, h = [wrench(t["hover"])], 1e-4
    for k in range(len(t["hover"])):
        d = np.eye(len(t["hover"]))[k] * h
        # Lift changes only in second order; what is left of the first belongs to the thrusts.
        turn = (wrench(t["hover"] + d) - wrench(t["hover"] - d)) @ load / (2 * h)
        out.append((turn * [0, 1, 1, 1])[:, None])
    return np.concatenate(out, 1)


def share(b: np.ndarray, top: np.ndarray, n_servos: int) -> np.ndarray:
    """(motors + servos, 4): the smallest movements that give a wanted lift and torques, each
    measured against what it can do."""
    weight = np.concatenate([top, np.full(n_servos, REACH)])
    return weight[:, None] * np.linalg.pinv(b * weight, rcond=1e-6)


def why_not(spec: Spec) -> str:
    """ "" if the lifting motors can hold it in the air in any wind, else what is missing."""
    ms = thrusters(spec)
    up = lifting(spec) if ms else np.zeros(0, bool)
    if up.sum() < 2:
        return "it needs several motors that point up"
    pos, _ = at_angles(spec, tilts(spec)["hover"])
    center = pos[up].mean(0)
    size = max(float(np.linalg.norm((pos[up] - center)[:, :2], axis=1).max()), 1e-3)
    ratio = [
        p.propeller.CP[0] / (2 * np.pi * max(p.propeller.CT[0], 1e-6)) * p.propeller.diameter
        if p.propeller else 0.0
        for p in ms
    ]  # fmt: skip
    # The centre of gravity hangs below tilting propellers, which is how two of them hold pitch.
    center = center + [0, 0, 0.3 * size] if len(servos(spec)) else center
    b = effect(spec, center, np.array(ratio), up / up.sum())
    b = b * np.array([1, 1 / size, 1 / size, 1 / size])[:, None]
    weight = np.concatenate([np.ones(len(ms)), np.full(len(servos(spec)), REACH)])
    u, s, _ = np.linalg.svd(b * weight)
    if len(s) == 4 and s[3] > 4e-3 * s[0]:
        return ""
    lost = ("lift", "roll", "pitch", "yaw")[int(np.argmax(np.abs(u[:, -1])))]
    return f"its lifting motors can't control {lost}"


def capable(spec: Spec) -> bool:
    return not why_not(spec)
