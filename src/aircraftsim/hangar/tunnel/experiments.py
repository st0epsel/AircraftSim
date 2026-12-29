"""Which points the wind tunnel computes, in which order, and from which earlier flow each starts
(docs/concepts/wind-tunnel.md, sections 2 and 3).

Below the stall the flow doesn't remember how it came about. There a point starts from the most
similar one, whatever is quickest: the speed before at the same angle, a neighbouring angle, or
another deflection. Near the stall it does remember. There a point is reached the way an aircraft
gets there: from the angle just below, on the same mesh and at the same speed."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, replace

import numpy as np

from ..spec import Experiment, Experiments, Spec, Surface
from ..surfaces import hinge_axis, turning
from .base import Flow, SolverError

FIRST = 4.0  # [deg] where a series starts: attached flow, already with lift
STALL = 10.0  # [deg] from here on the way to a point counts
ALPHA = (-8, -4, 0, 2, 4, 6, 8, 10, 12, 14, 16, 20)
SIDE_ALPHA, SIDE_BETA = (0, 6, 12), (5, 10, 20)
DEFLECT, DEFLECT_ALPHA = 10.0, 4  # one run per kind of surface
TABLE_DELTA, TABLE_ALPHA = (10, 20, -10, -20), (0, 8, 14)  # the full table
MOST = 600  # points
AROUND, AROUND_FULL = 45, 30  # [deg] between two directions for an aircraft without a wing


@dataclass(frozen=True)
class Task:
    shape: str  # "half", "full", "half s1+10 s2+10", ...
    alpha: float
    beta: float = 0.0
    deflect: tuple = ()  # ((surface id, degrees), ...)
    speed: float | None = None  # [m/s] None: the cruise speed
    down: bool = False  # reached from a larger angle, for the hysteresis of the stall
    start: str | None = None  # id of the point whose flow it starts from

    @property
    def id(self) -> str:
        out = f"{self.shape} a{self.alpha:g} b{self.beta:g}"
        return out + (f" v{self.speed:g}" if self.speed else "") + (" down" if self.down else "")

    @property
    def tilt(self) -> float | None:
        """Angle of the tilt mounts, if it isn't the one of normal flight."""
        found = re.search(r" t(-?[\d.]+)$", self.shape)
        return float(found[1]) if found else None

    def says(self, names: dict[str, str]) -> str:
        out = f"{self.alpha:g}° angle of attack"
        if self.tilt is not None:
            out += f", mounts at {self.tilt:g}°"
        if self.beta:
            out += f", {self.beta:g}° sideslip"
        if self.speed:
            out += f", {self.speed:g} m/s"
        if self.deflect:
            out += ", " + " and ".join(f"{names.get(i, i)} at {d:g}°" for i, d in self.deflect)
        return out + (", from above" if self.down else "")


# ------------------------------------------------------------------------------- directions
# The user counts angles from the aircraft's direction of flight. A task has the true ones, in the
# aircraft's own axes, so that finished points stay valid when that direction is changed.
def ahead(spec: Spec) -> np.ndarray:
    """(3, 3): columns are the axes the user's angles count from."""
    return turning(spec.flight_direction)


def true_angles(spec: Spec, alpha: float, beta: float) -> tuple[float, float]:
    """Angle of attack and sideslip in the aircraft's axes, -180..180 and -90..90."""
    if not any(spec.flight_direction) and abs(alpha) <= 90 and abs(beta) < 90:
        return float(alpha), float(beta)
    return _angles(ahead(spec) @ Flow(1.0, alpha, beta).motion)


def seen_angles(spec: Spec, alpha: float, beta: float) -> tuple[float, float]:
    """The other way round, for showing them."""
    if not any(spec.flight_direction):
        return alpha, beta
    return _angles(ahead(spec).T @ Flow(1.0, alpha, beta).motion)


def _angles(m: np.ndarray) -> tuple[float, float]:
    b = np.degrees(np.arcsin(np.clip(m[1], -1, 1)))
    if np.hypot(m[0], m[2]) < 1e-3:  # straight from the side
        return 0.0, float(np.sign(b) * 90)
    a = round(float(np.degrees(np.arctan2(m[2], m[0]))), 2)
    return 180.0 if a == -180 else a + 0.0, round(float(b), 2) + 0.0


# ---------------------------------------------------------------------------------- shapes
def kinds(spec: Spec, even: bool) -> list[list[Surface]]:
    """Control surfaces, left and right partner together."""
    left, out = list(spec.surfaces), []
    while left:
        s = left.pop(0)
        group = [s]
        if even:
            mine = np.array(s.hinge) * np.array([1, -1, 1])
            for o in left:
                other = np.array(o.hinge)
                if min(np.abs(mine - other).max(), np.abs(mine[::-1] - other).max()) < 0.01:
                    group.append(o)
                    left.remove(o)
                    break
        out.append(group)
    return out


def upright(s: Surface) -> bool:
    return abs(hinge_axis(np.array(s.hinge[0]), np.array(s.hinge[1]))[1]) < 0.3


def right_one(group: list[Surface]) -> Surface:
    return max(group, key=lambda s: s.hinge[0][1] + s.hinge[1][1])


def shape_name(spec: Spec, even: bool, deflect=(), beta: float = 0.0, whole=False,
               tilt: float | None = None) -> str:  # fmt: skip
    """Name of the shape with these deflections and angle of the tilt mounts. Half of it is enough
    if everything is the same on both sides; that holds for flaps in pairs, not for rudders."""
    deg = {i: d for i, d in deflect if d}
    if even and not beta and not whole:
        same = all(
            len(g) == 2 and not upright(g[0]) and deg.get(g[0].id) == deg.get(g[1].id)
            for g in kinds(spec, True) if any(s.id in deg for s in g)
        )  # fmt: skip
    else:
        same = False
    end = [f"t{tilt:g}"] if tilt is not None and spec.of("tilt") else []
    return " ".join(["half" if same else "full", *(f"{i}{d:+g}" for i, d in deg.items()), *end])


# -------------------------------------------------------------------------------- the rows
def default_rows(spec: Spec, even: bool, full: bool = False) -> Experiments:
    """The sweep that a table to fly with needs."""
    if not spec.glides:  # from every side
        step = AROUND_FULL if full else AROUND
        round_ = [float(a) for a in range(-180 + step, 181, step)]
        side = [float(b) for b in range(step, 90, step)]
        both = lambda bs: bs if even else [k * b for b in bs for k in (1, -1)]
        return Experiments(rows=[
            Experiment(alpha=round_), Experiment(alpha=round_, beta=both(side)),
            Experiment(alpha=[0.0], beta=both([90.0])),
        ])  # fmt: skip
    rows = [Experiment(alpha=list(ALPHA))]
    if not full:
        for g in kinds(spec, even):
            rows.append(Experiment(alpha=[DEFLECT_ALPHA], deflect={s.id: DEFLECT for s in g}))
    side = SIDE_BETA if even else tuple(k * b for b in SIDE_BETA for k in (1, -1))
    rows.append(Experiment(alpha=list(SIDE_ALPHA), beta=list(side)))
    if full:
        if even:  # the same mesh as with one surface deflected
            rows.append(Experiment(alpha=list(TABLE_ALPHA), whole=True))
        for g in kinds(spec, even):
            rows += [Experiment(alpha=list(TABLE_ALPHA), deflect={right_one(g).id: d})
                     for d in TABLE_DELTA]  # fmt: skip
    return Experiments(rows=rows)


def rows_of(spec: Spec, even: bool, full: bool = False) -> Experiments:
    return default_rows(spec, even, full) if full or not spec.experiments else spec.experiments


def plan(spec: Spec, even: bool, full: bool = False, cruise: float = 15.0,
         everything: bool = False) -> list[Task]:  # fmt: skip
    """All points in the order they are computed. ``everything``: with those switched off."""
    ex, known = rows_of(spec, even, full), {s.id for s in spec.surfaces}
    tasks: dict[str, Task] = {}
    for row in ex.rows:
        if not row.on:
            continue
        turn = tuple((i, float(d)) for i, d in sorted(row.deflect.items()) if d and i in known)
        for v in row.speeds or [None]:
            v = None if v is None or abs(v / cruise - 1) < 0.005 else float(v)
            for b in row.beta:
                for a in row.alpha:
                    a_, b_ = true_angles(spec, a, b)
                    shape = shape_name(spec, even, turn, b_, row.whole, ex.tilt)
                    t = Task(shape, a_, b_, turn, v)
                    tasks.setdefault(t.id, t)
    if ex.down:  # back from the largest angle, where the way counts
        for t in list(tasks.values()):
            top = max(o.alpha for o in tasks.values() if _series(o) == _series(t))
            if STALL - 4 <= t.alpha < top and top > STALL:
                t = replace(t, down=True)
                tasks[t.id] = t
    if len(tasks) > MOST:
        raise SolverError(f"{len(tasks)} points are too many: {MOST} at most")
    wing = spec.glides
    out = arrange(tasks.values(), cruise, wing)
    return out if everything else arrange([t for t in out if t.id not in ex.off], cruise, wing)


# ------------------------------------------------------------------------------- the order
def _series(t: Task) -> tuple:
    return t.shape, t.beta, t.speed


def _stalls(alpha: float) -> bool:
    return abs(alpha) > STALL


def may_start(t: Task, o: Task, cruise: float) -> bool:
    """Can ``t`` start from the flow of ``o`` without getting a wrong history?"""
    if o.down and not t.down:
        return False
    if not _stalls(t.alpha) and not t.down:
        return not _stalls(o.alpha)
    same = o.shape == t.shape and o.beta == t.beta
    same &= abs((o.speed or cruise) / (t.speed or cruise) - 1) < 0.01
    if t.down:
        return same and o.alpha > t.alpha
    return same and 0 <= o.alpha * np.sign(t.alpha) <= abs(t.alpha)


def distance(t: Task, o: Task, cruise: float) -> float:
    """How different two flows are; roughly in degrees."""
    a, b = dict(t.deflect), dict(o.deflect)
    turn = sum(abs(a.get(i, 0) - b.get(i, 0)) for i in {*a, *b})
    speed = abs(np.log((t.speed or cruise) / (o.speed or cruise)))
    mesh = 1.0 if t.shape != o.shape else 0.0
    return abs(t.alpha - o.alpha) + abs(t.beta - o.beta) + 0.2 * turn + 0.5 * speed + mesh


def arrange(tasks: Iterable[Task], cruise: float, wing: bool = True) -> list[Task]:
    """Order and starting point. Shape by shape, since each needs a mesh; the first ones first.
    Without a wing the directions are far apart and every point starts from rest."""
    tasks = [replace(t, start=None) for t in tasks]
    shapes = list(dict.fromkeys(t.shape for t in tasks))
    v = lambda t: t.speed or cruise
    rank = {}
    for t in tasks:
        if not _stalls(t.alpha) and not t.down:  # angle by angle, speeds rising
            up = t.alpha >= FIRST
            rank[t.id] = (0, not up, abs(t.alpha - FIRST), v(t))
        elif not t.down:  # speed by speed, angles growing
            rank[t.id] = (1, t.alpha < 0, v(t), abs(t.alpha))
        else:
            rank[t.id] = (2, 0, v(t), -t.alpha)
    beta = lambda t: (abs(t.beta), t.beta < 0)
    tasks.sort(key=lambda t: (shapes.index(t.shape), *beta(t), *rank[t.id]))
    out: list[Task] = []
    for t in tasks:
        known = [o for o in out if wing and may_start(t, o, cruise)]
        if known:  # among equals the latest one
            best = min(reversed(known), key=lambda o: distance(t, o, cruise))
            t = replace(t, start=best.id)
        out.append(t)
    return out


def straight_enough(points: list[tuple[float, float, float, float]]) -> list[float]:
    """Angles that could be left out: lift, drag and moment lie where their neighbours say.
    ``points``: (alpha, CL, CD, Cm), of one series."""
    out, points = [], sorted(points)
    for (a0, *p), (a, *q), (a1, *r) in zip(points[:-2], points[1:-1], points[2:], strict=True):
        if _stalls(a1) or _stalls(a0) or out and out[-1] == a0:
            continue
        s = (a - a0) / (a1 - a0)
        off = [abs(y - (1 - s) * x - s * z) for x, y, z in zip(p, q, r, strict=True)]
        if off[0] < 0.01 and off[1] < 0.001 and off[2] < 0.004:
            out.append(a)
    return out
