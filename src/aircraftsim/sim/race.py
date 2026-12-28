"""Timed runs through a course of gates (game layer, outside the differentiable core).

A course is an ordered list of gates: a start gate, intermediate gates and a finish gate.
``RaceDetector`` turns gate passages and strikes into a run: clock, splits, and a result at
the finish. ``course_line`` is the smooth line through the gates that the viewer draws, and
``guide_run`` flies it at a steady speed, as a first ghost to follow.

See docs/concepts/races.md.
"""

from __future__ import annotations

import hashlib
import json
import math

import numpy as np

from .gates import Gate

G0 = 9.80665
BANK_ACCEL = 8.0  # m/s^2, sideways acceleration the guide allows a multirotor (39 deg of bank)
MULTIROTOR_SPEED = 12.0  # m/s, top speed of the multirotor guide


def is_course(gates) -> bool:
    """A start gate first, a finish gate last and only plain gates between."""
    roles = [g.role for g in gates]
    return len(roles) >= 2 and roles == ["start", *["gate"] * (len(roles) - 2), "finish"]


def course_id(gates) -> str:
    """Fingerprint of the geometry: runs on a changed course are not comparable."""
    size = lambda g: (*g.center, g.heading, g.width, g.height)
    key = [[*(round(float(x), 4) for x in size(g)), g.role] for g in gates]
    return hashlib.sha1(json.dumps(key).encode()).hexdigest()[:10]


def course_line(gates, step: float = 1.0) -> np.ndarray:
    """Points (n, 3) about ``step`` metres apart on a smooth curve through the gate centres,
    crossing every gate at a right angle. Cubic Hermite pieces whose end tangents make a
    symmetric turn (nearly) a circular arc."""
    pieces = []
    for a, b in zip(gates[:-1], gates[1:], strict=True):
        p0, p1 = np.array(a.center, float), np.array(b.center, float)
        d0, d1 = (np.array([math.cos(g.heading), math.sin(g.heading), 0.0]) for g in (a, b))
        chord = p1 - p0
        c = np.linalg.norm(chord)
        cos_half = np.clip([d0 @ chord / c, d1 @ chord / c], -1, 1)  # angles tangent - chord
        half = float(np.mean(np.arccos(cos_half)))
        size = c / math.cos(min(half, 1.4) / 2) ** 2  # arc of angle 2 * half over the chord
        s = np.linspace(0, 1, max(8, math.ceil(size / step)) + 1)[:, None]
        h00, h10 = 2 * s**3 - 3 * s**2 + 1, s**3 - 2 * s**2 + s
        h01, h11 = 1 - h00, s**3 - s**2
        q = h00 * p0 + h10 * size * d0 + h01 * p1 + h11 * size * d1
        pieces.append(q if not pieces else q[1:])
    return np.concatenate(pieces)


def curvature(line: np.ndarray) -> np.ndarray:
    """Curvature of the ground track [1/m] at every point of a line."""
    d1 = np.gradient(line[:, :2], axis=0)
    d2 = np.gradient(d1, axis=0)
    speed = np.maximum(np.linalg.norm(d1, axis=1), 1e-9)
    return (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / speed**3


def guide_run(gates, kind: str, cruise_speed: float, rate_hz: float = 20.0) -> dict:
    """The course line flown at constant speed as ``{t, pos, quat, time, splits}``, banked
    like a coordinated turn. It is computed, not flown: a guide, not a proof of feasibility."""
    line = course_line(gates, step=0.5)
    ds = np.linalg.norm(np.diff(line, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(ds)])
    k = curvature(line)
    smooth = np.ones(9) / 9
    k = np.convolve(np.pad(k, 4, mode="edge"), smooth, mode="valid")
    v = cruise_speed
    if kind == "multirotor":
        v = min(MULTIROTOR_SPEED, math.sqrt(BANK_ACCEL / max(float(np.abs(k).max()), 1e-6)))
    t = np.arange(0.0, s[-1] / v, 1.0 / rate_hz)
    t = np.append(t, s[-1] / v)
    at = lambda y: np.interp(t * v, s, y)
    pos = np.stack([at(line[:, i]) for i in range(3)], axis=1)
    d = np.gradient(line, axis=0)
    yaw = at(np.unwrap(np.arctan2(d[:, 1], d[:, 0])))
    pitch = at(np.arctan2(-d[:, 2], np.hypot(d[:, 0], d[:, 1])))
    roll = np.arctan(v**2 * at(k) / G0)
    passed = [int(np.argmin(np.linalg.norm(line - g.center, axis=1))) for g in gates]
    splits = [
        {"gate": g.name, "time": float(s[i] / v)}
        for g, i in zip(gates[1:], passed[1:], strict=True)
    ]
    return {
        "t": t.tolist(),
        "pos": pos.tolist(),
        "quat": quat_from_euler(roll, pitch, yaw).tolist(),
        "time": splits[-1]["time"],
        "splits": splits,
        "speed": v,
    }


def quat_from_euler(roll, pitch, yaw) -> np.ndarray:
    """Quaternions [w, x, y, z] body -> NED for arrays of angles."""
    (cr, sr), (cp, sp), (cy, sy) = ((np.cos(a / 2), np.sin(a / 2)) for a in (roll, pitch, yaw))
    return np.stack(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ],
        axis=-1,
    )


class RaceDetector:
    """One run through a course.

    ``standing``: the aircraft was placed in the start gate, so the clock starts at t = 0 and
    the run can become a personal best. Otherwise the clock starts when the aircraft flies
    through the start gate, and the run is practice.
    """

    def __init__(self, gates: tuple[Gate, ...], standing: bool, best: dict | None = None):
        if not is_course(gates):
            raise ValueError("a course needs a start gate, plain gates and a finish gate")
        self.gates = gates
        self.standing = standing
        self.best = best  # personal best to compare with: {"time", "splits": [{"time"}, ...]}
        self.t0: float | None = 0.0 if standing else None
        self.next = 1 if standing else 0
        self.splits: list[dict] = []
        self.early: set[int] = set()  # flown through before their turn
        self.strike_msg: str | None = None
        self.result: dict | None = None

    @property
    def running(self) -> bool:
        return self.t0 is not None and self.result is None

    def strike(self, msg: str):
        """The aircraft crashed or hit something: the run can no longer count."""
        if self.running and self.strike_msg is None:
            self.strike_msg = msg.removeprefix("CRASH: ")

    def update(self, passages: list[dict]) -> list[dict]:
        """Take the frame's gate passages (``GateDetector``) in flight order; returns events."""
        events = []
        for p in passages:
            i, last = p["index"], len(self.gates) - 1
            if self.result is not None:
                break
            if p["direction"] < 0:
                if self.running and i > 0:
                    events.append(self._event(p, f"{p['gate']}: wrong way", False))
            elif i == 0:
                if self.t0 is None:
                    self.t0, self.next = p["t_cross"], 1
                    events.append(self._event(p, "clock started", True))
            elif not self.running:
                continue
            elif i == self.next:
                self.early.discard(i)
                split = {"gate": p["gate"], "time": p["t_cross"] - self.t0}
                split["delta"] = self._delta(split["time"])
                self.splits.append(split)
                self.next += 1
                if i == last:
                    self._finish(split["time"])
                events.append(self._event(p, self._split_text(split), True))
            elif i == last:
                self._finish(p["t_cross"] - self.t0)
                events.append(self._event(p, "finish, but the run does not count", False))
            elif i > self.next:
                self.early.add(i)
                want = self.gates[self.next].name
                events.append(self._event(p, f"{p['gate']} too early: {want} comes first", False))
        return events

    def _delta(self, time: float) -> float | None:
        ref = (self.best or {}).get("splits") or []
        k = len(self.splits)
        return time - ref[k]["time"] if k < len(ref) else None

    @staticmethod
    def _split_text(split: dict) -> str:
        delta = "" if split["delta"] is None else f" ({split['delta']:+.2f})"
        return f"{split['gate']}  {split['time']:.2f} s{delta}"

    @staticmethod
    def _event(p: dict, msg: str, ok: bool) -> dict:
        return {
            "kind": "gate",
            "gate": p["gate"],
            "direction": p["direction"],
            "ok": ok,
            "msg": msg,
        }

    def _finish(self, time: float):
        problems = [] if self.strike_msg is None else [self.strike_msg]
        for i in range(self.next, len(self.gates) - 1):
            what = "flown through too early" if i in self.early else "missed"
            problems.append(f"{self.gates[i].name} {what}")
        best = (self.best or {}).get("time")
        ok = not problems
        self.result = {
            "ok": ok,
            "time": time,
            "problems": problems,
            "practice": not self.standing,
            "best": best,
            "new_best": ok and self.standing and (best is None or time < best),
        }

    def state(self, t: float) -> dict:
        """Per-frame summary for the viewer."""
        clock = None if self.t0 is None else max(0.0, t - self.t0)
        if self.result is not None:
            clock = self.result["time"]
        started = [0] if self.t0 is not None else []
        return {
            "clock": clock,
            "next": self.next if self.result is None else None,
            "passed": [*started, *range(1, self.next)] if self.t0 is not None else [],
            "splits": self.splits,
            "valid": self.strike_msg is None,
            "standing": self.standing,
            "result": self.result,
        }
