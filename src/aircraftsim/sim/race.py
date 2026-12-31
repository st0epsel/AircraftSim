"""Timed runs through a course of gates (game layer, outside the differentiable core).

A course is an ordered list of gates: a start gate, intermediate gates and a finish gate. With
``laps`` it is a closed loop: no finish gate, the start gate ends every lap and the run.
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


def is_course(gates, laps: int = 0) -> bool:
    """A start gate first, a finish gate last and only plain gates between. With ``laps`` a start
    gate and at least two plain ones."""
    roles = [g.role for g in gates]
    if laps:
        return len(roles) >= 3 and roles == ["start", *["gate"] * (len(roles) - 1)]
    return len(roles) >= 2 and roles == ["start", *["gate"] * (len(roles) - 2), "finish"]


def flown(gates, laps: int = 0) -> tuple[Gate, ...]:
    """The gates in the order they are flown through, on a loop with every lap."""
    return (*tuple(gates) * laps, gates[0]) if laps else tuple(gates)


def course_id(gates, laps: int = 0) -> str:
    """Fingerprint of the geometry: runs on a changed course are not comparable."""
    size = lambda g: (*g.center, g.heading, g.width, g.height)
    key = [[*(round(float(x), 4) for x in size(g)), g.role] for g in gates]
    for k, g in zip(key, gates, strict=True):  # upright ones as before there were others
        k += ["tilt", round(float(g.tilt), 4)] if g.tilt else []
    if laps:
        key.append(["laps", laps])
    return hashlib.sha1(json.dumps(key).encode()).hexdigest()[:10]


def course_line(gates, step: float = 1.0) -> np.ndarray:
    """Points (n, 3) about ``step`` metres apart on a smooth curve through the gate centres,
    crossing every gate at a right angle. Cubic Hermite pieces whose end tangents make a
    symmetric turn (nearly) a circular arc."""
    pieces = []
    for a, b in zip(gates[:-1], gates[1:], strict=True):
        p0, p1 = np.array(a.center, float), np.array(b.center, float)
        d0, d1 = (g.axes[:, 0] for g in (a, b))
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


def guide_run(
    gates, kind: str, cruise_speed: float, rate_hz: float = 20.0, laps: int = 0, floor=None
) -> dict:
    """The course line flown at constant speed as ``{t, pos, quat, time, splits}``, banked
    like a coordinated turn. It is computed, not flown: a guide, not a proof of feasibility.
    ``floor``: a place to start from, with a straight climb into the start gate."""
    n, order = len(gates), flown(gates, laps)
    line = course_line(order, step=0.5)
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
    pairs = zip(order[:-1], order[1:], strict=True)
    passed = np.cumsum([len(course_line(p, step=0.5)) - 1 for p in pairs])
    splits = [
        split_name(gates, k % n if laps else k, k, laps) | {"time": float(s[i] / v)}
        for k, i in enumerate(passed, start=1)
    ]
    quat = quat_from_euler(roll, pitch, yaw)
    if floor is not None:
        climb = float(np.linalg.norm(pos[0] - floor)) / v
        ahead = np.linspace(0.0, 1.0, math.ceil(climb * rate_hz) + 1)[:-1]
        level = quat_from_euler(0.0, 0.0, gates[0].heading)
        t = np.concatenate([ahead * climb, t + climb])
        pos = np.concatenate([floor + ahead[:, None] * (pos[0] - floor), pos])
        quat = np.concatenate([np.tile(level, (len(ahead), 1)), quat])
        for split in splits:
            split["time"] += climb
    return {
        "t": t.tolist(),
        "pos": pos.tolist(),
        "quat": quat.tolist(),
        "time": splits[-1]["time"],
        "splits": splits,
        "speed": v,
    }


def split_name(gates, i: int, k: int, laps: int) -> dict:
    """Name of the ``k``-th split, taken in gate ``i``: on a loop with its lap."""
    if not laps:
        return {"gate": gates[i].name}
    lap = (k - 1) // len(gates) + 1
    name = gates[i].name if i else "finish" if lap == laps else f"end of lap {lap}"
    return {"gate": name, "lap": lap}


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

    ``standing``: the aircraft was placed in the start gate, or with ``floor`` on the ground
    behind it, so the clock starts at t = 0 and the run can become a personal best. From the
    floor the start gate has to be flown through first. Otherwise the clock starts when the
    aircraft flies through the start gate, and the run is practice.
    """

    def __init__(
        self,
        gates: tuple[Gate, ...],
        standing: bool,
        best: dict | None = None,
        laps: int = 0,
        floor: bool = False,
    ):
        if not is_course(gates, laps):
            raise ValueError("a course needs a start gate, plain gates and a finish gate")
        self.gates = gates
        self.laps = laps
        # Index of the gate that comes at each place; ``next`` counts the places.
        n = len(gates)
        self.order = [k % n for k in range(n * laps + 1)] if laps else list(range(n))
        self.standing = standing
        self.best = best  # personal best to compare with: {"time", "splits": [{"time"}, ...]}
        self.t0: float | None = 0.0 if standing else None
        self.next = 1 if standing and not floor else 0
        self.splits: list[dict] = []
        self.early: set[int] = set()  # flown through before their turn
        self.missed: list[str] = []  # gates left out in earlier laps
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
            i, last = p["index"], len(self.order) - 1
            if self.result is not None:
                break
            if p["direction"] < 0:
                if self.running and i > 0:
                    events.append(self._event(p, f"{p['gate']}: wrong way", False))
            elif i == 0 and (self.next == 0 or not self.laps):
                if self.next == 0:
                    msg = "start gate" if self.running else "clock started"
                    self.t0 = self.t0 if self.running else p["t_cross"]
                    self.next = 1
                    events.append(self._event(p, msg, True))
            elif not self.running:
                continue
            elif i == self.order[self.next]:
                self.early.discard(i)
                split = split_name(self.gates, i, self.next, self.laps)
                split["time"] = p["t_cross"] - self.t0
                split["delta"] = self._delta(split["time"])
                self.splits.append(split)
                if self.next == last:
                    self._finish(split["time"])
                self.next += 1
                events.append(self._event(p, self._split_text(split), True))
            elif i == self.order[last]:  # the finish, or the end of a lap
                end = self._lap_end()
                if self.laps and self.next == end - len(self.gates) + 1:
                    continue  # through the start gate again before the lap has begun
                if end == last:
                    self._finish(p["t_cross"] - self.t0)
                    events.append(self._event(p, "finish, but the run does not count", False))
                else:
                    self.missed += self._left_out(end)
                    self.early.clear()
                    self.next = end + 1
                    events.append(self._event(p, "gates missed: the run does not count", False))
            elif i > self.order[self.next] and (self.next == 0 or self.order[self.next] > 0):
                if self.next:  # before the start gate nothing counts yet
                    self.early.add(i)
                want = self.gates[self.order[self.next]].name
                events.append(self._event(p, f"{p['gate']} too early: {want} comes first", False))
        return events

    def _lap_end(self) -> int:
        """Place at which the present lap ends."""
        n = len(self.gates)
        return ((self.next - 1) // n + 1) * n if self.laps else n - 1

    def _left_out(self, end: int) -> list[str]:
        out = []
        for k in range(self.next, end):
            i = self.order[k]
            what = "flown through too early" if i in self.early else "missed"
            lap = f"lap {(k - 1) // len(self.gates) + 1}: " if self.laps else ""
            out.append(f"{lap}{self.gates[i].name} {what}")
        return out

    def _delta(self, time: float) -> float | None:
        ref = (self.best or {}).get("splits") or []
        k = self.next - 1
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
        problems += self.missed + self._left_out(len(self.order) - 1)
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
        done, k = self.result is not None, self.next
        passed = [] if self.t0 is None else list(range(k))
        n = len(self.gates)
        lap = max(0, min(k, len(self.order) - 1) - 1) // n + 1
        if self.laps and passed:  # the gates of this lap; the start gate until it is next
            first = 1 if done else (lap - 1) * n + 1
            ends = [0] if done or self.order[k] else []
            passed = ends + [i for i in self.order[first:k] if i]
            passed = sorted(set(passed))
        return {
            "clock": clock,
            "next": None if done else self.order[k],
            "passed": passed,
            "lap": lap if self.laps else None,
            "laps": self.laps or None,
            "gate": k - (lap - 1) * n - 1 if self.laps and k and not done else None,
            "splits": self.splits,
            "valid": self.strike_msg is None and not self.missed,
            "standing": self.standing,
            "result": self.result,
        }
