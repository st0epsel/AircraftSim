"""Real terrain as the surroundings of a course (game layer): reads a landscape folder that the
map loader (swissloader) made, and tells what of it can be hit. Its files are described there in
docs/format.md. Concept: docs/concepts/worlds.md, section 5.

The physics core keeps its flat ground. Everything is lifted by ``lift``, so that this flat
ground lies below the deepest point of the terrain and is never reached.
"""

from __future__ import annotations

import functools
import json
import math
import os
import re
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

from .obstacles import Cylinder

ROOT = Path(os.environ.get("AIRCRAFTSIM_LANDSCAPES", "landscapes"))
FORMAT = 2
BELOW = 10.0  # [m] from the flat ground of the physics up to the deepest point
CROWN = (0.6, 0.2, 0.95)  # what is solid of a crown: share of its radius; from, to of the height
NAME = re.compile(r"[a-z0-9][a-z0-9_-]{0,47}")


def names() -> list[str]:
    return sorted(p.parent.name for p in ROOT.glob("*/landscape.json"))


def load(name: str) -> Landscape:
    """Raises ``ValueError`` if there is none or it can't be read."""
    path = ROOT / name / "landscape.json"
    if not NAME.fullmatch(name) or not path.is_file():
        there = ", ".join(names()) or "none"
        raise ValueError(f"there is no landscape “{name}” in {ROOT}/ (there: {there})")
    return _load(path.absolute(), path.stat().st_mtime_ns)


@functools.lru_cache(maxsize=4)
def _load(path: Path, stamp: int) -> Landscape:
    try:
        return Landscape(path.parent)
    except (OSError, KeyError, ValueError) as e:
        raise ValueError(f"the landscape {path.parent.name} can't be read: {e}") from None


class Landscape:
    """Positions are NED metres, as everywhere in the program, with ``lift`` in them."""

    def __init__(self, folder: Path):
        info = json.loads((folder / "landscape.json").read_text(encoding="utf-8"))
        if info.get("format") != FORMAT:
            raise ValueError(f"it has the format {info.get('format')}, needed is {FORMAT}")
        read = lambda file, n: np.fromfile(folder / file, "<f4").reshape(-1, n)
        area, tiles = info["area"], info["tiles"]
        self.name, self.revision, self.half = folder.name, info["revision"], info["size"] / 2
        self._step, self._side, self._fine = area["step"], tiles["size"], tiles["step"]
        coarse = read(area["heights"], round(info["size"] / self._step) + 1)
        n = round(self._side / self._fine) + 1
        fine = [(t["at"], read(t["heights"], n)) for t in tiles["list"]]
        low = min(float(z.min()) for z in (coarse, *(z for _, z in fine)))
        self.lift = float(math.ceil(BELOW - low))
        self._coarse, self._tiles = coarse, fine
        trees = read(info["tables"]["trees"]["file"], 11)
        solid = [m for m in info["meshes"].values() if m["solid"]]
        corners = [read(m["file"], len(m["columns"]))[:, :3] for m in solid]
        ned = lambda p: np.stack([p[:, 1], p[:, 0], -p[:, 2] - self.lift], axis=1).astype(float)
        self.solids = (
            Ground(self),
            Trees(ned(trees), *trees[:, [3, 7, 8]].T.astype(float)),
            Houses(ned(np.concatenate([np.zeros((0, 3)), *corners])).reshape(-1, 3, 3)),
        )

    def ground(self, north, east) -> np.ndarray:
        """Height of the terrain above the flat ground of the physics [m]; outside the area that
        of its edge."""
        top = 2 * self.half - 1e-3
        y = np.clip(np.atleast_1d(np.asarray(north, float)) + self.half, 0, top)
        x = np.clip(np.atleast_1d(np.asarray(east, float)) + self.half, 0, top)
        z = map_coordinates(self._coarse, [y / self._step, x / self._step], float, order=1)
        for (i, j), h in self._tiles:
            a, b = x - i * self._side, y - j * self._side
            on = (a >= 0) & (b >= 0) & (a < self._side) & (b < self._side)
            if on.any():
                z[on] = map_coordinates(h, [b[on] / self._fine, a[on] / self._fine], order=1)
        return z + self.lift


class _Everywhere:
    """A shape for ``ObstacleDetector`` that finds out by itself what is near."""

    middle, radius = np.zeros(3), math.inf


class Ground(_Everywhere):
    name = "ground"

    def __init__(self, land: Landscape):
        self.land = land

    def hits(self, p0: np.ndarray, p1: np.ndarray) -> np.ndarray:
        a, b = (-p[:, 2] - self.land.ground(p[:, 0], p[:, 1]) for p in (p0, p1))
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(a <= 0, 0.0, np.where(b <= 0, a / (a - b), np.inf))


def _ball(p0, p1) -> tuple[np.ndarray, float]:
    """Middle and radius of a ball around all these segments."""
    p = np.concatenate([p0, p1])
    middle = 0.5 * (p.min(0) + p.max(0))
    return middle, float(np.linalg.norm(p - middle, axis=1).max())


class Trees(_Everywhere):
    """Every tree is a thin cylinder, the trunk, and a wide one, the inner part of the crown."""

    name = "tree"

    def __init__(self, foot, height, trunk, crown):
        self.foot, self.height, self.trunk = foot, height, trunk
        self.crown = np.maximum(CROWN[0] * crown, trunk)
        self._near = cKDTree(foot[:, :2]) if len(foot) else None
        self._most = float(self.crown.max(initial=0.0))

    def hits(self, p0: np.ndarray, p1: np.ndarray) -> np.ndarray:
        out = np.full(len(p0), np.inf)
        if self._near is None:
            return out
        middle, r = _ball(p0, p1)
        for i in self._near.query_ball_point(middle[:2], r + self._most):
            (n, e, d), h = self.foot[i], self.height[i]
            if d - h > middle[2] + r:
                continue
            crown = (n, e, d - CROWN[1] * h)
            for c in (
                Cylinder("tree", (n, e, d), float(self.trunk[i]), float(h)),
                Cylinder("tree", crown, float(self.crown[i]), float((CROWN[2] - CROWN[1]) * h)),
            ):
                out = np.minimum(out, c.hits(p0, p1))
        return out


class Houses(_Everywhere):
    """The triangles of walls and roofs."""

    name = "house"

    def __init__(self, triangles: np.ndarray):  # (n, 3, 3)
        self.corners = triangles
        middle = triangles.mean(1)
        self._r = np.linalg.norm(triangles - middle[:, None], axis=2).max(1, initial=0.0)
        self._near = cKDTree(middle) if len(triangles) else None
        self._most = float(self._r.max(initial=0.0))

    def hits(self, p0: np.ndarray, p1: np.ndarray) -> np.ndarray:
        out = np.full(len(p0), np.inf)
        if self._near is None:
            return out
        middle, r = _ball(p0, p1)
        i = np.array(self._near.query_ball_point(middle, r + self._most), int)
        i = i[np.linalg.norm(self._near.data[i] - middle, axis=1) <= r + self._r[i]]
        way = p1 - p0
        for a, b, c in self.corners[i]:  # Moeller and Trumbore
            u, v = b - a, c - a
            h = np.cross(way, v)
            det = h @ u
            with np.errstate(divide="ignore", invalid="ignore"):
                s = p0 - a
                x = (s * h).sum(1) / det
                q = np.cross(s, u)
                y = (way * q).sum(1) / det
                t = q @ v / det
                ok = (x >= 0) & (y >= 0) & (x + y <= 1) & (t >= 0) & (t <= 1)
            ok &= abs(det) > 1e-12
            out = np.where(ok, np.minimum(out, t), out)
        return out
