"""Fly-through gates (game layer, outside the differentiable core).

A gate is a rectangle in the world: centre (NED), the heading it is meant to be flown
through, width and height. It stands upright, or tilted for a way that climbs or falls.
``GateDetector`` checks, frame by frame, whether the straight segment between the previous
and the current vehicle position crosses the gate's plane inside the rectangle. That is
exact for any speed (no tunnelling at 60 Hz) and needs nothing from the physics. A passage
raises a flag and an event; there is no score yet. The frame is four boxes (``bar_boxes``)
for the strike detection in ``sim/obstacles.py``.

See docs/concepts/gates.md.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from .obstacles import Box


@dataclass(frozen=True)
class Gate:
    name: str
    center: tuple[float, float, float]  # NED [m]; z < 0 above the ground
    heading: float  # direction of passage [rad], 0 = north, pi/2 = east
    width: float  # inner opening [m]
    height: float  # inner opening [m]
    bar: float = 0.0  # frame thickness [m] (0 = 8 % of the smaller side)
    role: str = "gate"  # "start" | "gate" | "finish" (sim/race.py)
    tilt: float = 0.0  # the way through climbs by this angle [rad], negative: falls

    @property
    def way(self) -> np.ndarray:
        """Unit vector of the passage, NED."""
        flat = math.cos(self.tilt)
        north, east = flat * math.cos(self.heading), flat * math.sin(self.heading)
        return np.array([north, east, -math.sin(self.tilt)])

    @property
    def under(self) -> np.ndarray:
        """Unit vector from the middle to the lower side of the opening, NED."""
        lean = math.sin(self.tilt)
        north, east = lean * math.cos(self.heading), lean * math.sin(self.heading)
        return np.array([north, east, math.cos(self.tilt)])

    @property
    def thickness(self) -> float:
        return self.bar or 0.08 * min(self.width, self.height)

    def as_dict(self) -> dict:
        d = asdict(self)
        d["bar"] = self.thickness
        return d

    def bar_boxes(self) -> tuple[Box, ...]:
        """The frame around the opening as four boxes (what ``buildGate`` in world.js draws)."""
        w, h, t = self.width, self.height, self.thickness
        un, ue = -math.sin(self.heading), math.cos(self.heading)  # to the right of the passage
        bars = [  # offset to the right, offset to the lower side, width, height
            (0.0, -(h + t) / 2, w + 2 * t, t),
            (0.0, (h + t) / 2, w + 2 * t, t),
            (-(w + t) / 2, 0.0, t, h),
            ((w + t) / 2, 0.0, t, h),
        ]
        out = []
        for r, low, bw, bh in bars:
            (n, e, d), (dn, de, dd) = self.center, low * self.under
            at = (n + r * un + float(dn), e + r * ue + float(de), d + float(dd))
            name = f"{self.name} frame"
            out.append(Box(name, at, (t, bw, bh), self.heading, pitch=self.tilt))
        return tuple(out)

    def crossing(self, p0, p1) -> tuple[float, int] | None:
        """Fraction f in [0, 1] along p0 -> p1 where the segment passes through the opening,
        and the direction (+1 along ``heading``, -1 against it); None if it misses."""
        c = np.asarray(self.center, float)
        n = self.way
        u = np.array([-math.sin(self.heading), math.cos(self.heading), 0.0])
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        s0, s1 = float(n @ (p0 - c)), float(n @ (p1 - c))
        if s0 == s1 or (s0 < 0) == (s1 < 0):  # parallel or on the same side
            return None
        f = s0 / (s0 - s1)
        p = p0 + f * (p1 - p0) - c
        if abs(float(u @ p)) <= self.width / 2 and abs(float(self.under @ p)) <= self.height / 2:
            return f, (1 if s1 > s0 else -1)
        return None


def gate_ahead(distance: float, altitude: float, width: float, height: float, name="gate 1"):
    """A gate on the runway axis (north of the origin), flown through heading north."""
    return Gate(name, (distance, 0.0, -altitude), 0.0, width, height)


class GateDetector:
    """Detects gate passages between consecutive frame positions."""

    def __init__(self, gates=()):
        self.gates = tuple(gates)
        self.reset()

    def reset(self, pos=None):
        self._prev = None if pos is None else np.asarray(pos, float)
        self._t_prev = 0.0
        self.passed: list[dict] = []  # every passage since the reset, in order

    def update(self, t: float, pos) -> list[dict]:
        """New passages for this frame as events ``{"kind": "gate", "msg", ...}``."""
        p = np.asarray(pos, float)
        events = []
        if self._prev is not None:
            hits = []
            for i, g in enumerate(self.gates):
                c = g.crossing(self._prev, p)
                if c is not None:
                    hits.append((c[0], i, c[1]))
            for f, i, d in sorted(hits):
                g = self.gates[i]
                n = sum(1 for x in self.passed if x["gate"] == g.name and x["direction"] > 0)
                ok = d > 0
                msg = f"{g.name} passed" + ("" if ok else " (wrong way)")
                ev = {"kind": "gate", "t": t, "gate": g.name, "index": i, "direction": d,
                      "count": n + ok, "msg": msg,
                      "t_cross": self._t_prev + f * (t - self._t_prev)}  # fmt: skip
                self.passed.append(ev)
                events.append(ev)
        self._prev, self._t_prev = p, t
        return events

    def flag(self) -> dict:
        """Per-frame summary: number of correct passages and the last one."""
        ok = [x for x in self.passed if x["direction"] > 0]
        return {"passed": len(ok), "last": self.passed[-1] if self.passed else None}
