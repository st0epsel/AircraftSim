"""Obstacles and strike detection (game layer, outside the differentiable core).

Obstacles of a map are boxes and vertical cylinders in NED; a landscape has more kinds of
shapes and gives those near the aircraft (``solid.py``). ``ObstacleDetector`` checks, frame by
frame, whether the aircraft touches one: the swept path of every contact point (exact, so
no tunnelling) and the lines from the CG to those points (wing and fuselage) at finely
spaced poses. A strike is reported to the crash detector; the physics never sees it.

See docs/concepts/worlds.md.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

STEP = 0.05  # m, spacing of the intermediate poses for the airframe lines
MAX_STEPS = 200


@dataclass(frozen=True)
class Box:
    name: str
    center: tuple[float, float, float]  # NED [m]
    size: tuple[float, float, float]  # along, across, vertical [m] (along = north at yaw 0)
    yaw: float = 0.0  # about the vertical [rad]
    kind: str = "wall"  # appearance in the viewer
    pitch: float = 0.0  # its long side climbs by this angle [rad]; only frames of tilted gates

    def as_dict(self) -> dict:
        d = {"type": "box", **asdict(self)}
        del d["pitch"]  # the viewer draws gates itself
        return d

    @property
    def axes(self) -> np.ndarray:
        """Its directions along, across and down as columns; ``rows @ axes``: NED -> box."""
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        cp, sp = math.cos(self.pitch), math.sin(self.pitch)
        return np.array([[c * cp, -s, c * sp], [s * cp, c, s * sp], [-sp, 0.0, cp]])

    @property
    def middle(self) -> np.ndarray:
        return np.asarray(self.center, float)

    @property
    def radius(self) -> float:
        """Radius of the bounding sphere around ``middle``."""
        return 0.5 * math.sqrt(sum(s * s for s in self.size))

    def hits(self, p0: np.ndarray, p1: np.ndarray) -> np.ndarray:
        """For segments p0 -> p1 (n, 3): the fraction in [0, 1] where each one enters the
        box, inf if it misses (slab test in the box's axes)."""
        rot = self.axes
        a, d = (p0 - self.middle) @ rot, (p1 - p0) @ rot
        h = 0.5 * np.asarray(self.size, float)
        with np.errstate(divide="ignore", invalid="ignore"):
            t0, t1 = (-h - a) / d, (h - a) / d
        parallel = np.abs(d) < 1e-12
        inside = np.abs(a) <= h
        near = np.where(parallel, np.where(inside, -np.inf, np.inf), np.minimum(t0, t1))
        far = np.where(parallel, np.where(inside, np.inf, -np.inf), np.maximum(t0, t1))
        enter, leave = np.maximum(near.max(-1), 0.0), np.minimum(far.min(-1), 1.0)
        return np.where(enter <= leave, enter, np.inf)


@dataclass(frozen=True)
class Cylinder:
    name: str
    base: tuple[float, float, float]  # NED centre of the bottom face [m]
    r: float  # [m]
    height: float  # [m]
    kind: str = "pole"

    def as_dict(self) -> dict:
        return {"type": "cylinder", **asdict(self)}

    @property
    def middle(self) -> np.ndarray:
        return np.asarray(self.base, float) - [0.0, 0.0, 0.5 * self.height]

    @property
    def radius(self) -> float:
        return math.hypot(self.r, 0.5 * self.height)

    def hits(self, p0: np.ndarray, p1: np.ndarray) -> np.ndarray:
        """Like ``Box.hits``: infinite cylinder (quadratic) cut by the two end planes."""
        a, d = p0 - self.middle, p1 - p0
        qa = d[:, 0] ** 2 + d[:, 1] ** 2
        qb = a[:, 0] * d[:, 0] + a[:, 1] * d[:, 1]
        qc = a[:, 0] ** 2 + a[:, 1] ** 2 - self.r**2
        disc = qb**2 - qa * qc
        vertical, h = qa < 1e-18, 0.5 * self.height
        with np.errstate(divide="ignore", invalid="ignore"):
            root = np.sqrt(np.maximum(disc, 0.0))
            near = np.where(vertical, np.where(qc <= 0, -np.inf, np.inf), (-qb - root) / qa)
            far = np.where(vertical, np.where(qc <= 0, np.inf, -np.inf), (-qb + root) / qa)
            z0, z1 = (-h - a[:, 2]) / d[:, 2], (h - a[:, 2]) / d[:, 2]
        level, inside = np.abs(d[:, 2]) < 1e-12, np.abs(a[:, 2]) <= h
        z_near = np.where(level, np.where(inside, -np.inf, np.inf), np.minimum(z0, z1))
        z_far = np.where(level, np.where(inside, np.inf, -np.inf), np.maximum(z0, z1))
        enter = np.maximum(np.maximum(near, z_near), 0.0)
        leave = np.minimum(np.minimum(far, z_far), 1.0)
        return np.where((enter <= leave) & (vertical | (disc >= 0)), enter, np.inf)


# What only landscapes have (``solid.py``). Each has ``hits`` like ``Box`` and ``Cylinder``, and
# a name; the detector gets them already sorted out by place, so they need no bounding sphere.
@dataclass(frozen=True)
class Ellipsoid:
    """The crown of a broadleaf tree, a boulder."""

    name: str
    middle: np.ndarray  # NED [m]
    half: np.ndarray  # half sizes north, east, down [m]

    def hits(self, p0: np.ndarray, p1: np.ndarray) -> np.ndarray:
        a, d = (p0 - self.middle) / self.half, (p1 - p0) / self.half
        qa, qb = (d * d).sum(-1), (a * d).sum(-1)
        qc = (a * a).sum(-1) - 1.0
        disc = qb**2 - qa * qc
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (-qb - np.sqrt(np.maximum(disc, 0.0))) / qa
        return np.where(qc <= 0, 0.0, np.where((disc >= 0) & (t >= 0) & (t <= 1), t, np.inf))


@dataclass(frozen=True)
class Cone:
    """The crown of a conifer: a vertical cone with its tip on top."""

    name: str
    tip: np.ndarray  # NED [m]
    height: float
    r: float  # at the bottom [m]

    def hits(self, p0: np.ndarray, p1: np.ndarray) -> np.ndarray:
        """Looks every 10 cm, which is close enough for something made of twigs."""
        longest = float(np.linalg.norm(p1 - p0, axis=1).max(initial=0.0))
        f = np.linspace(0.0, 1.0, min(math.ceil(longest / 0.1), 400) + 1)
        q = p0[:, None] - self.tip + f[:, None] * (p1 - p0)[:, None]  # (n, len(f), 3)
        below = q[..., 2]
        wide = np.hypot(q[..., 0], q[..., 1]) * self.height <= self.r * below
        inside = wide & (below >= 0) & (below <= self.height)
        return np.where(inside.any(1), f[inside.argmax(1)], np.inf)


@dataclass(frozen=True)
class Rod:
    """A straight piece of wire, or a bar in any direction."""

    name: str
    a: np.ndarray  # NED [m]
    b: np.ndarray
    r: float

    def hits(self, p0: np.ndarray, p1: np.ndarray) -> np.ndarray:
        """Where a segment comes closest to the rod, if that is within its radius."""
        d, e, w = p1 - p0, self.b - self.a, p0 - self.a
        dd, ee, de = (d * d).sum(-1), float(e @ e), d @ e
        dw, ew = (d * w).sum(-1), w @ e
        safe = np.maximum(dd, 1e-18)
        across = dd * ee - de**2
        with np.errstate(divide="ignore", invalid="ignore"):
            s = np.where(across > 1e-9 * dd * ee, (de * ew - dw * ee) / across, 0.0)
        s = np.clip(s, 0.0, 1.0)
        t = np.clip((ew + s * de) / ee, 0.0, 1.0)
        s = np.where(dd > 0, np.clip((t * de - dw) / safe, 0.0, 1.0), 0.0)
        gap = w + s[:, None] * d - t[:, None] * e
        return np.where((gap * gap).sum(-1) <= self.r**2, s, np.inf)


@dataclass(frozen=True)
class Mesh:
    """Triangles, for example of a house. Its surface counts, not what is inside."""

    name: str
    faces: np.ndarray  # (n, 3 corners, 3) NED [m]

    def hits(self, p0: np.ndarray, p1: np.ndarray) -> np.ndarray:
        lo, hi = np.minimum(p0, p1).min(0), np.maximum(p0, p1).max(0)
        near = (self.faces.min(1) <= hi).all(1) & (self.faces.max(1) >= lo).all(1)
        out = np.full(len(p0), np.inf)
        if not near.any():
            return out
        a, b, c = np.moveaxis(self.faces[near], 1, 0)
        u, v, d = b - a, c - a, (p1 - p0)[:, None]  # against all faces: (n, faces, 3)
        h = np.cross(d, v)
        det = (h * u).sum(-1)
        s = p0[:, None] - a
        q = np.cross(s, u)
        with np.errstate(divide="ignore", invalid="ignore"):
            x, y, t = (s * h).sum(-1) / det, (q * d).sum(-1) / det, (q * v).sum(-1) / det
            ok = (x >= 0) & (y >= 0) & (x + y <= 1) & (t >= 0) & (t <= 1)
        return np.where(ok, t, np.inf).min(1)


def body_to_ned(quat) -> np.ndarray:
    """Rotation matrix body -> NED of the quaternion [w, x, y, z]."""
    w, x, y, z = np.asarray(quat, float) / np.linalg.norm(quat)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


class ObstacleDetector:
    """Detects the first strike per frame between the airframe and a list of shapes.
    ``land``: gives more of them around a place (``solid.Land``)."""

    def __init__(self, shapes=(), body_points=None, point_names=(), land=None):
        self.land = land
        self.shapes = tuple(shapes)
        pts = np.zeros((0, 3)) if body_points is None else np.asarray(body_points, float)
        self.points = np.vstack([np.zeros((1, 3)), pts])  # the CG first
        names = list(point_names) or [f"point {i}" for i in range(len(pts))]
        self.names = ["airframe", *names]
        self.reach = float(np.linalg.norm(self.points, axis=1).max())
        self._mid = np.array([s.middle for s in self.shapes]).reshape(-1, 3)
        self._rad = np.array([s.radius for s in self.shapes])
        self._prev: np.ndarray | None = None

    def _place(self, pos, quat) -> np.ndarray:
        return np.asarray(pos, float) + self.points @ body_to_ned(quat).T

    def reset(self, pos=None, quat=(1.0, 0.0, 0.0, 0.0)):
        self._prev = None if pos is None else self._place(pos, quat)

    def update(self, t: float, pos, quat) -> list[dict]:
        """Strike in this frame, if any, as ``[{"kind": "crash", "reason", "msg", ...}]``."""
        cur = self._place(pos, quat)
        prev, self._prev = self._prev, cur
        if prev is None:
            return []
        shapes = self._near(prev, cur)
        if self.land is not None:
            both = np.concatenate([prev, cur])
            shapes += self.land.near(both.min(0), both.max(0))
        return self._strike(t, prev, cur, shapes) if shapes else []

    def _near(self, prev, cur) -> list:
        if not self.shapes:
            return []
        # Broad phase: bounding spheres of the shapes against the CG path of this frame.
        travel = cur[0] - prev[0]
        s = np.clip((self._mid - prev[0]) @ travel / max(float(travel @ travel), 1e-12), 0, 1)
        gap = np.linalg.norm(self._mid - (prev[0] + s[:, None] * travel), axis=1)
        return [self.shapes[i] for i in np.flatnonzero(gap <= self._rad + self.reach)]

    def _strike(self, t: float, prev, cur, shapes) -> list[dict]:
        n = len(self.points)
        steps = math.ceil(np.linalg.norm(cur - prev, axis=1).max() / STEP)
        f = np.linspace(0.0, 1.0, max(1, min(steps, MAX_STEPS)) + 1)
        poses = prev + f[:, None, None] * (cur - prev)  # (len(f), n, 3)
        ends = poses[:, 1:].reshape(-1, 3)
        cgs = np.repeat(poses[:, 0], n - 1, axis=0)
        best = None  # (fraction of the frame, shape, point, part of the airframe)
        for shape in shapes:
            sweep = shape.hits(prev, cur)
            k = int(np.argmin(sweep))
            if np.isfinite(sweep[k]) and (best is None or sweep[k] < best[0]):
                best = (float(sweep[k]), shape, self.names[k])
            hit = np.flatnonzero(np.isfinite(shape.hits(cgs, ends))) if n > 1 else []
            if len(hit):
                j, k = divmod(int(hit[0]), n - 1)
                if best is None or f[j] < best[0]:
                    best = (float(f[j]), shape, f"airframe ({self.names[k + 1]} side)")
        if best is None:
            return []
        _, shape, part = best
        return [
            {
                "kind": "crash",
                "t": t,
                "reason": "obstacle_strike",
                "object": shape.name,
                "point": part,
                "msg": f"CRASH: {part} hit {shape.name}",
            }
        ]
