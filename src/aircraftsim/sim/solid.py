"""What is solid in a landscape: its ground, and the trees, houses, masts, cables and boulders on
it (game layer, NumPy). It reads the same files as the viewer, so what you see is what you hit.

``Land.heights`` gives the ground to the physics, in small pieces (``fdm/terrain.py``);
``Land.near`` gives the strike detection the few shapes around the aircraft. See
docs/concepts/worlds.md.
"""

from __future__ import annotations

import functools
import json
import math
from collections.abc import Callable
from pathlib import Path

import numpy as np

from .obstacles import Box, Cone, Cylinder, Ellipsoid, Mesh, Rod

WIRE = 0.04  # [m] smallest radius that counts: the airframe is looked at every 5 cm of its way
LEVEL = math.radians(7)  # steepest place to start from
ROOM = 12.0  # [m] around it without trees and houses
SEARCH = 800.0  # [m] how far from the middle it may be
ARMS = ((0.97, 0.11), (0.84, 0.16), (0.71, 0.13))  # of a pylon: height, half width per its height
# Wires beside the middle of a cable: across, down. Of a pylon as shares of its height, else [m].
WIRES = {
    "pole": ((-1, 0), (0, 0), (1, 0)),
    "pylon": ((0, 0), *((s * w, 1.05 - y) for y, w in ARMS for s in (-1, 1))),
    "cableway": ((-2, 0), (2, 0)),
    "cable": ((0, 0),),
}
MASTS = (
    "a power pole", "a pylon", "a cableway support", "a mast", "a chimney", "a crane",
    "a wind turbine",
)  # fmt: skip


class Group:
    """Many things of one sort. ``lo`` and ``hi`` (n, 3) are their bounding boxes, ``make(i)``
    the shapes of one of them."""

    def __init__(self, lo, hi, make: Callable[[int], list]):
        middle = 0.5 * (lo[:, 0] + hi[:, 0])
        self.order = np.argsort(middle, kind="stable")
        self.lo, self.hi, self.middle = lo[self.order], hi[self.order], middle[self.order]
        self.wide = float((0.5 * (hi - lo)[:, 0]).max(initial=0.0))
        self.make = functools.lru_cache(maxsize=512)(make)

    def near(self, lo, hi) -> list:
        a = np.searchsorted(self.middle, lo[0] - self.wide)
        b = np.searchsorted(self.middle, hi[0] + self.wide)
        ok = ((self.lo[a:b] <= hi) & (self.hi[a:b] >= lo)).all(1)
        return [s for i in self.order[a:b][ok] for s in self.make(int(i))]


def bilinear(z, i, j):
    a = np.clip(i.astype(int), 0, z.shape[0] - 2)
    b = np.clip(j.astype(int), 0, z.shape[1] - 2)
    p, q = i - a, j - b
    return (z[a, b] * (1 - q) + z[a, b + 1] * q) * (1 - p) + (
        z[a + 1, b] * (1 - q) + z[a + 1, b + 1] * q
    ) * p


class Land:
    def __init__(self, folder: Path):
        self.folder = folder
        self.info = info = json.loads((folder / "landscape.json").read_text(encoding="utf-8"))
        self.size = info["size"]
        area, tiles = info["area"], info["tiles"]
        self.step = area["step"]
        n = round(self.size / self.step) + 1
        self.area = self._floats(area["heights"]).reshape(n, n)
        self.side, self.tile_step = tiles["size"], tiles["step"]
        self.count = max(1, round(self.size / self.side))
        m = round(self.side / self.tile_step) + 1
        self.look = np.full((self.count, self.count), -1)
        for k, t in enumerate(tiles["list"]):
            self.look[t["at"][1], t["at"][0]] = k
        found = [self._floats(t["heights"]).reshape(m, m) for t in tiles["list"]]
        self.tiles = np.stack(found) if found else np.zeros((0, m, m), np.float32)
        self.far = info["horizon"]
        if self.far:
            self.around = self._floats(self.far["heights"]).reshape(self.far["rings"], -1)
        self.groups = [*self._trees(), *self._rocks(), *self._houses(), *self._masts()]

    def _floats(self, name: str) -> np.ndarray:
        return np.fromfile(self.folder / name, "<f4")

    def _table(self, name: str) -> dict[str, np.ndarray]:
        t = self.info["tables"].get(name)
        if not t or not t["count"]:
            return {}
        rows = self._floats(t["file"]).reshape(t["count"], -1).astype(float)
        return dict(zip(t["columns"], rows.T, strict=True))

    # ------------------------------------------------------------------ ground
    def heights(self, north, east) -> np.ndarray:
        """Height of the ground [m, up] like the viewer draws it, also outside the area."""
        north, east = np.broadcast_arrays(np.asarray(north, float), np.asarray(east, float))
        shape = north.shape
        north, east = north.ravel(), east.ravel()
        half = 0.5 * self.size
        x = np.clip(east + half, 0, self.size - 1e-3)
        y = np.clip(north + half, 0, self.size - 1e-3)
        out = bilinear(self.area, y / self.step, x / self.step)
        k = self.look[(y / self.side).astype(int), (x / self.side).astype(int)]
        if (k >= 0).any():
            f = k >= 0
            i, j = y[f] % self.side / self.tile_step, x[f] % self.side / self.tile_step
            m = self.tiles.shape[1]
            a = np.clip(i.astype(int), 0, m - 2)
            b = np.clip(j.astype(int), 0, m - 2)
            p, q, z = i - a, j - b, self.tiles
            out[f] = (z[k[f], a, b] * (1 - q) + z[k[f], a, b + 1] * q) * (1 - p) + (
                z[k[f], a + 1, b] * (1 - q) + z[k[f], a + 1, b + 1] * q
            ) * p
        away = np.maximum(abs(north), abs(east)) > half
        if self.far and away.any():
            out[away] = self._horizon(north[away], east[away])
        return out.reshape(shape)

    def _horizon(self, north, east):
        h, (rings, spokes) = self.far, self.around.shape
        r = np.clip(np.hypot(north, east), h["inner"], h["outer"])
        i = np.log(r / h["inner"]) / math.log(h["outer"] / h["inner"]) * (rings - 1)
        j = np.arctan2(east, north) / (2 * math.pi) % 1.0 * spokes
        a, b = np.clip(i.astype(int), 0, rings - 2), j.astype(int) % spokes
        p, q, z, c = i - a, j - j.astype(int), self.around, (b + 1) % spokes
        return (z[a, b] * (1 - q) + z[a, c] * q) * (1 - p) + (
            z[a + 1, b] * (1 - q) + z[a + 1, c] * q
        ) * p

    def height(self, north: float, east: float) -> float:
        return float(self.heights(north, east))

    def slope(self, north: float, east: float, reach: float = 1.0) -> np.ndarray:
        """Rise per metre to the north and to the east, across ``reach`` on both sides."""
        r = np.array([1.0, -1.0, 0.0, 0.0]) * reach
        z = self.heights(north + r, east + r[[2, 3, 0, 1]])
        return np.array([z[0] - z[1], z[2] - z[3]]) / (2 * reach)

    # ------------------------------------------------------------------ things on it
    def near(self, lo, hi) -> list:
        """All shapes whose bounding boxes touch the box from ``lo`` to ``hi`` (NED)."""
        return [s for g in self.groups for s in g.near(lo, hi)]

    def _trees(self):
        t = self._table("trees")
        if not t:
            return
        kinds = [k["shape"] for k in self.info["tree_kinds"]]
        fir = np.array([k == "fir" for k in kinds])[t["kind"].astype(int)]
        foot = np.stack([t["north"], t["east"], -t["up"]], 1)
        tall, crown, trunk = t["height"], t["crown"], np.maximum(t["trunk"], 0.05)
        # On steep ground the lowest boughs of conifers are missing, and by a street the crowns of
        # all trees begin higher, like in the viewer.
        bare = np.zeros(len(tall))
        if s := self._table("stems"):
            bow = s["rise"] + 1.4 * np.hypot(s["east"], s["north"])
            at = s["tree"].astype(int)
            steep = np.where(fir[at], np.minimum(0.42, 0.85 * bow / tall[at]), 0)
            street = (s["east"] == 0) & (s["north"] == 0)
            bare[at] = np.where(street, np.minimum(0.6, s["rise"] / tall[at]), steep)
        low = bare + np.where(fir, 0.1, 0.22) * (1 - bare)

        def make(i):
            n, e, d = foot[i]
            h, r = float(tall[i]), float(crown[i])
            name = "a tree"
            stem = Cylinder(name, (n, e, d), float(trunk[i]), 0.9 * h)
            if fir[i]:
                return [stem, Cone(name, np.array([n, e, d - h]), h * (1 - float(low[i])), r)]
            half = 0.5 * (1 - float(low[i])) * h
            return [stem, Ellipsoid(name, np.array([n, e, d - h + half]), np.array([r, r, half]))]

        wide = np.maximum(crown, trunk)[:, None] * [[1, 1]]
        yield Group(
            np.column_stack([foot[:, :2] - wide, foot[:, 2] - tall]),
            np.column_stack([foot[:, :2] + wide, foot[:, 2]]),
            make,
        )

    def _rocks(self):
        t, m = self._table("rock"), self.info["models"].get("rock")
        if not t or not m:
            return
        p = self._floats(m["file"])[: 3 * m["vertices"]].reshape(-1, 3)
        lo, hi = p.min(0), p.max(0)
        # The same all around, as wide as the mean of both sides.
        r = 0.25 * (hi[0] - lo[0] + hi[2] - lo[2]) * t["size"]
        half = np.stack([r, r, 0.5 * (hi[1] - lo[1]) * t["size"]], 1)
        up = t["up"] + 0.5 * (hi[1] + lo[1]) * t["size"]
        mid = np.stack([t["north"], t["east"], -up], 1)
        yield Group(mid - half, mid + half, lambda i: [Ellipsoid("a boulder", mid[i], half[i])])

    def _houses(self):
        for m in self.info["meshes"].values():
            if not m["solid"] or not m["count"]:
                continue
            rows = self._floats(m["file"]).reshape(m["count"], -1)
            k = [m["columns"].index(c) for c in ("north", "east", "up", "house")]
            faces = (rows[:, k[:3]] * [1, 1, -1]).reshape(-1, 3, 3)
            house = rows[::3, k[3]]
            order = np.argsort(house, kind="stable")
            faces, house = faces[order], house[order]
            first = np.flatnonzero(np.r_[True, np.diff(house) != 0])
            last = np.r_[first[1:], len(house)]
            lo = np.minimum.reduceat(faces.min(1), first)
            hi = np.maximum.reduceat(faces.max(1), first)
            make = lambda i, faces=faces, a=first, b=last: [Mesh("a house", faces[a[i] : b[i]])]
            yield Group(lo, hi, make)

    def _masts(self):
        t, c = self._table("masts"), self._table("cables")
        keys = ("north", "east", "up", "height", "kind", "heading", "reach")
        masts = list(zip(*(t[k].tolist() for k in keys), strict=True)) if t else []
        shapes = [s for m in masts for s in mast(*m)]
        if c:
            for row in zip(*(v.tolist() for v in c.values()), strict=True):
                shapes += wires(dict(zip(c, row, strict=True)), masts)
        if not shapes:
            return
        lo, hi = (np.array(v) for v in zip(*map(bounds, shapes), strict=True))
        yield Group(lo, hi, lambda i: [shapes[i]])

    # ------------------------------------------------------------------ where to start
    def _free(self, north, east, up, r) -> bool:
        at = np.array([north, east, -up])
        return not self.near(at - r, at + r)

    @functools.cached_property
    def start(self) -> tuple[tuple[float, float, float], float]:
        """A level place without trees and houses near the middle [NED], and the direction in
        which one gets away most easily. For maps without a start gate."""
        k = np.arange(-int(SEARCH // 10), int(SEARCH // 10) + 1) * 10.0
        n, e = (v.ravel() for v in np.meshgrid(k, k, indexing="ij"))
        order = np.argsort(np.hypot(n, e), kind="stable")
        n, e = n[order], e[order]
        inside = np.maximum(abs(n), abs(e)) < 0.5 * self.size - 50
        n, e = n[inside], e[inside]
        rise = [self.heights(n + a, e + b) for a, b in ((8, 0), (-8, 0), (0, 8), (0, -8), (0, 0))]
        steep = np.hypot(rise[0] - rise[1], rise[2] - rise[3]) / 16
        level = steep < math.tan(LEVEL)
        for i in np.flatnonzero(level):
            up = float(rise[4][i])
            if self._free(n[i], e[i], up + ROOM + 0.3, np.array([ROOM, ROOM, ROOM])):
                at = float(n[i]), float(e[i])
                return (*at, -up), self._way_out(*at, up)
        return (0.0, 0.0, -self.height(0.0, 0.0)), 0.0

    def _way_out(self, north, east, up) -> float:
        best = (-1.0, 0.0)
        for k in range(16):
            a = k * math.pi / 8
            d = np.arange(20.0, 500.0, 10.0)
            n, e, path = north + d * math.cos(a), east + d * math.sin(a), up + 2 + 0.1 * d
            blocked = self.heights(n, e) > path - 1
            far = int(np.argmax(blocked)) if blocked.any() else len(d)
            for j in range(far):
                if not self._free(n[j], e[j], path[j], np.array([6.0, 6.0, 2.0])):
                    far = j
                    break
            if far > best[0]:
                best = (far, a)
        return best[1]

    def floor(self, north, east, heading, above) -> tuple[tuple[float, float, float], float] | None:
        """A level free place behind a gate, ``above`` [m] over the origin, None if there is none
        from 3 m to twice its height above the ground behind it, straight or a little aside."""
        high = max(3.0, above - self.height(north, east))
        places = [(s, a) for a in (0, 15, -15, 30, -30, 45, -45)
                  for s in (1.0, 0.85, 1.2, 0.7, 1.4, 0.55, 1.7, 2.0)]  # fmt: skip
        for share, aside in places:
            d, way = max(3.0, share * high), heading + math.radians(aside)
            n, e = north - d * math.cos(way), east - d * math.sin(way)
            up = self.height(n, e)
            if np.hypot(*self.slope(n, e)) > math.tan(2 * LEVEL) or up > above - 1.0:
                continue
            if self._free(n, e, up + 1.2, np.array([1.0, 1.0, 1.0])):
                return (n, e, -up), way
        return None


# ---------------------------------------------------------------------- masts and cables
def tower(name, n, e, up, tall, foot, top, yaw, parts=4) -> list[Box]:
    """A tower that gets thinner, as boxes. ``foot``, ``top``: half widths."""
    out = []
    for k in range(parts):
        w = 2 * (foot + (top - foot) * (k + 0.5) / parts)
        middle = (n, e, -(up + tall * (k + 0.5) / parts))
        out.append(Box(name, middle, (w, w, tall / parts), yaw))
    return out


def mast(n, e, up, h, kind, yaw, reach) -> list:
    """The shapes of one mast, with the sizes that ``landscape/obstacles.js`` draws."""
    kind = int(kind)
    name = MASTS[kind]
    pole = lambda r, tall=h: Cylinder(name, (n, e, -up), r, tall)
    beam = lambda long, wide, y: Box(name, (n, e, -(up + y)), (long, wide, 0.3), yaw)
    if kind == 0:
        return [pole(0.13), beam(0.12, 2.3, h - 0.3)]
    if kind == 1:
        arms = [beam(1.0, 2 * w * h, y * h) for y, w in ARMS]
        return [*tower(name, n, e, up, h, 0.055 * h + 0.4, 0.3, yaw), *arms]
    if kind == 2:
        return [pole(min(0.55, 0.16 + 0.012 * h)), beam(3.2, 4.2, h - 0.15)]
    if kind == 3:
        if h <= 18:
            return [pole(0.14)]
        return [*tower(name, n, e, up, 0.9 * h, 0.012 * h + 0.35, 0.3, yaw), pole(0.07)]
    if kind == 4:
        return [pole(max(0.6, 0.026 * h))]
    along = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    if kind == 5:
        r, y = reach or 0.7 * h, h - min(7.0, 0.15 * h)
        hub = np.array([n, e, -(up + y + 0.6)])
        jib = Rod(name, hub - 0.28 * r * along, hub + r * along, 0.8)
        return [*tower(name, n, e, up, y, 0.9, 0.9, yaw, 1), jib, pole(0.14)]
    r = reach or 0.38 * h  # a wind turbine: one can fly between its blades, they aren't solid
    hub = np.array([n, e, -(up + h - r)])
    return [
        pole(0.018 * h, h - r),
        Rod(name, hub - 0.05 * r * along, hub + 0.12 * r * along, 0.045 * r),
    ]


def wires(c: dict, masts: list) -> list[Rod]:
    """A cable as its single wires, each in straight pieces."""
    a = np.array([c["north"], c["east"], -c["up"]])
    b = np.array([c["to_north"], c["to_east"], -c["to_up"]])
    way = b - a
    long = math.hypot(way[0], way[1])
    aside = np.array([-way[1], way[0], 0.0]) / max(long, 1e-6)
    ends = []
    for p in (a, b):
        m = next((m for m in masts if math.hypot(m[0] - p[0], m[1] - p[1]) < 2.5), None)
        side = aside
        if m is not None and m[4] < 3:  # the wires hang on its arms
            side = np.array([-math.sin(m[5]), math.cos(m[5]), 0.0])
            side = -side if side @ aside < 0 else side
        ends.append((m, side))
    kind = int(c["kind"])
    steel = kind == 0 and any(m is not None and m[4] == 1 for m, _ in ends)
    sort = "pylon" if steel else ("pole", "cableway", "cable")[kind]
    name = "a cable" if kind else "a power line"
    size = [(m[3] if m is not None and m[4] == 1 else 12.0) if steel else 1.0 for m, _ in ends]
    parts = min(64, max(6, math.ceil(long / 8)))
    t = np.linspace(0.0, 1.0, parts + 1)[:, None]
    out = []
    for across, down in WIRES[sort]:
        p, q = (
            v + side * across * h + [0.0, 0.0, down * h]
            for v, (_, side), h in zip((a, b), ends, size, strict=True)
        )
        line = p + (q - p) * t + np.array([0.0, 0.0, 4 * c["sag"]]) * t * (1 - t)
        out += [Rod(name, u, v, WIRE) for u, v in zip(line[:-1], line[1:], strict=True)]
    return out


def bounds(s) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(s, Rod):
        return np.minimum(s.a, s.b) - s.r, np.maximum(s.a, s.b) + s.r
    if isinstance(s, Cylinder):
        half = np.array([s.r, s.r, 0.5 * s.height])
    else:
        c, d = abs(math.cos(s.yaw)), abs(math.sin(s.yaw))
        x, y, z = 0.5 * np.array(s.size)
        half = np.array([c * x + d * y, d * x + c * y, z])
    return s.middle - half, s.middle + half


@functools.lru_cache(maxsize=2)
def _load(folder: Path, stamp: int) -> Land:
    return Land(folder)


def land(name: str | None) -> Land | None:
    """The landscape of a map, None without one or if it can't be used."""
    from . import landscapes

    if name is None or landscapes.problem(name):
        return None
    folder = landscapes.folder(name)
    return _load(folder, (folder / "landscape.json").stat().st_mtime_ns)
