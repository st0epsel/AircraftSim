"""Obstacles and strike detection (game layer, outside the differentiable core).

Obstacles are boxes and vertical cylinders in NED. ``ObstacleDetector`` checks, frame by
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


def axes(yaw: float, pitch: float = 0.0) -> np.ndarray:
    """Columns: forward, right and down of something that points to ``yaw`` and up by ``pitch``."""
    c, s, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    return np.array([[c * cp, -s, c * sp], [s * cp, c, s * sp], [-sp, 0.0, cp]])


@dataclass(frozen=True)
class Box:
    name: str
    center: tuple[float, float, float]  # NED [m]
    size: tuple[float, float, float]  # along, across, vertical [m] (along = north at yaw 0)
    yaw: float = 0.0  # about the vertical [rad]
    kind: str = "wall"  # appearance in the viewer
    pitch: float = 0.0  # nose up, after the yaw [rad]; only frames of tilted gates have one

    def as_dict(self) -> dict:
        d = {"type": "box", **asdict(self)}
        if not self.pitch:
            del d["pitch"]
        return d

    @property
    def axes(self) -> np.ndarray:
        """Its directions along, across and down as columns, in NED."""
        return axes(self.yaw, self.pitch)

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
        rot = self.axes  # rows @ rot: NED -> box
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
    """Detects the first strike per frame between the airframe and a list of shapes."""

    def __init__(self, shapes=(), body_points=None, point_names=()):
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
        if prev is None or not self.shapes:
            return []
        # Broad phase: bounding spheres of the shapes against the CG path of this frame.
        travel = cur[0] - prev[0]
        s = np.clip((self._mid - prev[0]) @ travel / max(float(travel @ travel), 1e-12), 0, 1)
        gap = np.linalg.norm(self._mid - (prev[0] + s[:, None] * travel), axis=1)
        near = np.flatnonzero(gap <= self._rad + self.reach)
        if not near.size:
            return []
        n = len(self.points)
        steps = math.ceil(np.linalg.norm(cur - prev, axis=1).max() / STEP)
        f = np.linspace(0.0, 1.0, max(1, min(steps, MAX_STEPS)) + 1)
        poses = prev + f[:, None, None] * (cur - prev)  # (len(f), n, 3)
        ends = poses[:, 1:].reshape(-1, 3)
        cgs = np.repeat(poses[:, 0], n - 1, axis=0)
        best = None  # (fraction of the frame, shape, point, part of the airframe)
        for i in near:
            shape = self.shapes[i]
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
