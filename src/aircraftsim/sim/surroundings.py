"""What flight code may know about the world: the next gate, the course line and the nearest
obstacle (game layer, once per frame). Concept: docs/concepts/signal-channels.md."""

from __future__ import annotations

import math

import numpy as np

from ..control.channels import N_FRAME, SLICES, TYPES
from .obstacles import Box
from .race import course_line, flown
from .worlds import World


class Surroundings:
    def __init__(self, world: World):
        self.world = world
        self.line = course_line(world.loop, 0.5) if world.course else None
        shapes = world.shapes()
        boxes = [s for s in shapes if isinstance(s, Box)]
        tubes = [s for s in shapes if not isinstance(s, Box)]
        self._mid = np.array([s.middle for s in [*boxes, *tubes]]).reshape(-1, 3)
        self._half = np.array([s.size for s in boxes]).reshape(-1, 3) / 2
        self._yaw = np.array([s.yaw for s in boxes])
        self._r = np.array([s.r for s in tubes])
        self._h = np.array([s.height for s in tubes]) / 2

    def nearest(self, pos) -> tuple[float, np.ndarray]:
        """Distance to the nearest surface (0 inside) and the unit vector towards it."""
        d = np.asarray(pos, float) - self._mid
        n = len(self._yaw)
        c, s = np.cos(self._yaw), np.sin(self._yaw)
        b, t = d[:n], d[n:]
        local = np.stack([c * b[:, 0] + s * b[:, 1], c * b[:, 1] - s * b[:, 0], b[:, 2]], axis=1)
        local -= np.clip(local, -self._half, self._half)
        away_b = np.stack(
            [c * local[:, 0] - s * local[:, 1], s * local[:, 0] + c * local[:, 1], local[:, 2]], 1
        )
        out = np.hypot(t[:, 0], t[:, 1])
        k = np.maximum(out - self._r, 0.0) / np.maximum(out, 1e-9)
        dz = t[:, 2] - np.clip(t[:, 2], -self._h, self._h)
        away = np.concatenate([away_b, np.stack([k * t[:, 0], k * t[:, 1], dz], axis=1)])
        dist = np.linalg.norm(away, axis=1)
        i = int(np.argmin(dist))
        return float(dist[i]), -away[i] / dist[i] if dist[i] > 0 else np.zeros(3)

    def vector(self, pos, place: int = 0) -> np.ndarray:
        """The channels ``/course`` and ``/obstacles``. ``place``: which gate comes next, counted
        in the order of flight."""
        out = np.zeros(N_FRAME, np.float32)
        first = SLICES["course"]["active"].start

        def put(channel, **values):
            for name in TYPES[channel]._fields:
                s = SLICES[channel][name]
                out[s.start - first : s.stop - first] = values[name]

        if self.line is not None:
            order = flown(self.world.gates, self.world.laps)
            g = order[min(place, len(order) - 1)]
            i = int(np.argmin(np.linalg.norm(self.line - np.asarray(pos, float), axis=1)))
            along = self.line[min(i + 1, len(self.line) - 1)] - self.line[max(i - 1, 0)]
            heading = math.remainder(g.heading, 2 * math.pi)
            put("course", active=1, gate=g.center, heading=heading, point=self.line[i],
                direction=along / np.linalg.norm(along))  # fmt: skip
        if len(self._mid):
            distance, direction = self.nearest(pos)
            put("obstacles", active=1, distance=distance, direction=direction)
        return out
