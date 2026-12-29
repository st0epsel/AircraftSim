"""The mesh of the wind tunnel: ready-made and own settings, what they lead to, and pictures of the
finished mesh, cut along planes (docs/concepts/wind-tunnel.md, section 4).

The pictures show the mesh the solver really uses: every line is the cut of a plane through a face
between two cells, read from OpenFOAM's files. Editor axes, metres."""

from __future__ import annotations

import gzip
import hashlib
import json
import re
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import numpy as np

from ..spec import Facing, Grid, Shell, Stall
from ..surfaces import edge_lines, lifting_rows
from .base import nothing

TURN = np.array([-1.0, 1.0, -1.0])  # editor axes <-> case axes
MESHES = {"coarse": 12, "medium": 16, "fine": 24}  # global cells per span
SHELLS = ((0.12, 1), (0.35, 2), (1.0, 3))  # distance in chords, doublings
GB_PER_MILLION = 2.2  # memory for a million cells, measured
RESERVE = 0.87  # of a memory limit: the forecast can be some 10 % too low
#: Goes up when the solver's settings change so much that older results are no longer comparable.
METHOD = 3
AXES = "xyz"


@dataclass(frozen=True, eq=False)
class Body:
    """What the mesh has to go around, seen from the settings. Editor axes, normals outwards."""

    tri: np.ndarray
    chord: float
    ends: np.ndarray = field(default_factory=nothing)  # side faces of drawn control surfaces
    gap: float = 0.0  # [mm] the narrowest gap beside them
    ahead: tuple = (1.0, 0.0, 0.0)  # direction of flight; the wind blows against it
    around: bool = False  # without a wing: the wind comes from every side in turn

    @cached_property
    def size(self) -> np.ndarray:
        """Length, span and height [m]"""
        return np.ptp(self.tri.reshape(-1, 3), axis=0)

    @property
    def span(self) -> float:
        return float(self.size.max())

    @cached_property
    def normals(self) -> tuple[np.ndarray, np.ndarray]:
        """Unit normals and areas of the faces."""
        n = np.cross(self.tri[:, 1] - self.tri[:, 0], self.tri[:, 2] - self.tri[:, 0])
        a = np.linalg.norm(n, axis=1)
        return n / np.maximum(a, 1e-30)[:, None], a / 2

    def facing(self, zone: Facing, rear=False) -> np.ndarray:
        """Which faces look into the wind (or away from it) within the angle. The wind comes
        against the direction of flight: one mesh serves all angles of attack."""
        x = self.normals[0] @ np.array(self.ahead) * (-1 if rear else 1)
        return (x >= np.cos(np.radians(zone.angle))) & (self.normals[1] > 0)

    @cached_property
    def lines(self) -> tuple[np.ndarray, np.ndarray]:
        """Leading and trailing edges."""
        return edge_lines(self.tri, EDGE_STEP * self.span)

    @cached_property
    def rows(self) -> list:
        """Every lifting surface: wings, tails, fins."""
        return lifting_rows(self.tri, ROW_STEP * self.span)

    def stall(self, zone: Stall) -> list[StallArea]:
        """Where the flow may separate: the rear part of the main wing's upper side, and of both
        sides of everything else, for a tail pushes down as well as up. Surfaces of about the same
        chord are one area, the main wing first."""
        out = []
        for r in sorted(self.rows, key=lambda r: (not r.main, -r.chord)):
            hit = r.at > zone.start
            if r.main and not zone.below:
                hit &= r.up > 0
            seg = r.seg[hit]
            if not len(seg):
                continue
            skin = float(np.linalg.norm(seg[:, 1] - seg[:, 0], axis=1).sum()) * ROW_STEP * self.span
            last = out[-1] if out else None
            if last and last.main == r.main and r.chord > 0.75 * last.chord:
                last.seg, last.skin = np.concatenate([last.seg, seg]), last.skin + skin
            else:
                out.append(StallArea(r.main, r.chord, zone.height * r.chord, seg, skin))
        return out


@dataclass
class StallArea:
    main: bool
    chord: float
    height: float  # [m] that gets the finer cells
    seg: np.ndarray  # (n, 2, 3) lines along the chord, close together
    skin: float  # [m²]


EDGE_STEP = 1 / 400  # of the span: distance of the planes that look for edges
ROW_STEP = 1 / 150  # the same for the areas of a stall


def preset(size: str, body: Body) -> Grid:
    """One of the ready-made meshes for this aircraft."""
    mm = 1000 * body.chord
    shells = [Shell(distance=round(d * mm, 1), coarser=k) for d, k in SHELLS]
    return Grid(base=round(1000 * body.span / MESHES[size], 1), shells=shells)


def resolve(grid: Grid, body: Body) -> Grid:
    """With a memory limit: the global cell with which the whole aircraft just fits into it."""
    if grid.memory is None:
        return grid
    lo, hi = 1.0, 1000 * body.span  # [mm]
    with_base = lambda b: grid.model_copy(update={"base": b})
    for _ in range(40):
        mid = np.sqrt(lo * hi)
        fits = GB_PER_MILLION * guess(with_base(mid), body)["whole"] / 1e6 <= RESERVE * grid.memory
        lo, hi = (lo, mid) if fits else (mid, hi)
    return with_base(float(f"{hi * 1.0005:.4g}"))


def digest(grid: Grid) -> str:
    """The memory limit itself doesn't matter, only the cells it led to."""
    d = grid.model_dump(exclude={"memory"})
    if d["stall"] is None:  # as before there was such a setting: earlier results stay valid
        del d["stall"]
    text = json.dumps([METHOD, d], sort_keys=True)
    return hashlib.sha1(text.encode()).hexdigest()[:8]


def label(size: str, grid: Grid) -> str:
    """Name of a mesh in files: own ones carry a mark of their settings."""
    return size if size in MESHES else f"own_{digest(grid)[:5]}"


def domain(grid: Grid, body: Body, half: bool) -> tuple[np.ndarray, np.ndarray]:
    """Corner of the box of air [m] and its number of global cells along x, y, z, in case axes
    (x downstream, y right, z up). A layer of cells always starts in the symmetry plane, so that
    half of the mesh is the same as in the whole one."""
    cell, p = grid.base / 1000, body.tri.reshape(-1, 3) * TURN
    lo, hi = p.min(0), p.max(0)
    up = lambda x: np.ceil(x * body.span / cell - 1e-6).astype(int)
    room = np.array([[grid.ahead, grid.beside, grid.below],
                     [grid.behind, grid.beside, grid.above]])  # fmt: skip
    wind = -np.array(body.ahead) * TURN
    if body.around:
        room[:] = max(grid.ahead, grid.beside)
    elif abs(wind[0]) < 0.99:  # upstream and downstream lie elsewhere
        room = np.maximum(room, grid.beside)
        for k in np.flatnonzero(np.abs(wind) > 0.5):
            room[:, k] = (grid.ahead, grid.behind)[:: 1 if wind[k] > 0 else -1]
    a = lo - np.array([up(room[0, 0]), 0, up(room[0, 2])]) * cell
    n = np.ceil((hi - a) / cell - 1e-6).astype(int)
    n += np.array([up(room[1, 0]), 0, up(room[1, 2])])
    side = int(np.ceil((max(-lo[1], hi[1]) + room[:, 1].max() * body.span) / cell - 1e-6))
    a[1], n[1] = (0.0, side) if half else (-side * cell, 2 * side)
    return a, np.maximum(n, 1)


# -------------------------------------------------------------------------------- forecast
def zones(grid: Grid, body: Body) -> list[dict]:
    """Where which cells are: for the table in the editor."""
    s = grid.surface
    out = [("Global mesh", grid.base, "wherever nothing else applies")]
    if grid.wake_length:
        far = f"{1000 * body.chord * grid.wake_length:.0f} mm behind"
        out.append(("Wake", min(grid.base, s * 2**grid.wake), far))
    for x in sorted(grid.shells, key=lambda x: -x.distance):
        out.append(("Shell", min(grid.base, s * 2**x.coarser), f"up to {x.distance:g} mm"))
    out.append(("Surface", s, f"{grid.steps} steps below the global mesh"))
    if len(body.ends):
        size = s / 2**grid.ends
        across = f"{body.gap / size:.1f} cells across the gap of {body.gap:g} mm"
        out.append(("Ends of surfaces", size, across if body.gap else "side faces, no gap"))
    if grid.sharp:
        out.append(("Sharp edges", s / 2**grid.sharp, "along the edge"))
    for name, rear in (("Front", False), ("Rear", True)):
        for z in sorted(grid.rear if rear else grid.front, key=lambda z: -z.angle):
            hit = body.facing(z, rear)
            part = body.normals[1][hit].sum() / body.normals[1].sum()
            to = "with" if rear else "against"
            where = f"faces {to} the wind within {z.angle:g}°: {100 * part:.1f} % of the skin"
            out.append((name, s / 2**z.finer, where))
    for z in body.stall(grid.stall) if grid.stall else ():
        name = "Stall, main wing" if z.main else "Stall, tail and fins"
        out.append((name, s / 2**grid.stall.finer, f"up to {1000 * z.height:.0f} mm off the skin"))
    if grid.trailing:
        out.append(("Trailing edges", s / 2**grid.trailing, "and thin places"))
    return [{"name": n, "size": round(v, 3), "where": w, "share": round(1000 * body.span / v)}
            for n, v, w in out]  # fmt: skip


def guess(grid: Grid, body: Body) -> dict:
    """Roughly how many cells the whole aircraft needs, and where they are."""
    s, big = grid.surface / 1000, grid.base / 1000
    skin = body.normals[1]
    thick = 1 + grid.between + 0.64 * grid.layers  # rows of cells of one size along a wall
    out = {"global": float(domain(grid, body, False)[1].prod())}
    near, at = 0.0, thick * s
    for x in sorted(grid.shells, key=lambda x: x.distance):
        size = min(big, s * 2**x.coarser)
        near += skin.sum() * max(0.0, x.distance / 1000 - at) / size**3
        at = max(at, x.distance / 1000)
    if grid.wake_length and not body.around:
        box = body.size + np.array([0.3 + grid.wake_length, 0.6, 1.5]) * body.chord
        near += box.prod() / min(big, s * 2**grid.wake) ** 3
    out["near"] = float(near)
    out["surface"] = float(1.1 * skin.sum() / s**2 * thick)
    fine = 0.0
    for rear, list_ in ((False, grid.front), (True, grid.rear)):
        for z in list_:
            q = s / 2**z.finer
            fine += float(z.finer > 0) * skin[body.facing(z, rear)].sum() / q**2 * thick * 1.3
    out["faces"] = float(fine)
    if grid.stall:
        q = s / 2**grid.stall.finer
        rows = lambda z: z.height / q + 0.64 * grid.layers
        out["stall"] = STALL_CELLS * sum(z.skin * rows(z) for z in body.stall(grid.stall)) / q**2
    length = np.linalg.norm(body.lines[1][:, 1] - body.lines[1][:, 0], axis=1).sum()
    if grid.ends and len(body.ends):
        q = s / 2**grid.ends
        out["faces"] += float(Body(body.ends, 0).normals[1].sum() / q**2 * thick * 1.3)
    out["edges"] = float(EDGE_CELLS * length / (s / 2**grid.trailing) if grid.trailing else 0)
    return out | {"whole": sum(out.values())}


STALL_CELLS = 1.5  # with the steps to the cells around; measured 1.45 and 1.6
EDGE_CELLS = 255  # around a trailing edge, seen from its end; measured


# ----------------------------------------------------------------------- OpenFOAM's files
def _lists(path: Path, *kinds: str) -> list[np.ndarray]:
    """The binary lists of a mesh file, one after the other."""
    raw, at, out = path.read_bytes(), 0, []
    at = raw.index(b"// * *")
    for kind in kinds:
        m = re.compile(rb"\n(\d+)\s*\(").search(raw, at)
        if not m:
            raise ValueError(f"{path.name}: can't be read")
        width = 3 if kind == "vector" else 1
        dtype = "<f8" if kind == "vector" else "<i4"
        n = int(m[1]) * width
        a = np.frombuffer(raw, dtype, n, m.end())
        out.append(a.reshape(-1, 3) if width == 3 else a)
        at = m.end() + a.nbytes
    return out


class Part:
    """The part of a mesh that one process computes."""

    def __init__(self, folder: Path):
        self.points = _lists(folder / "points", "vector")[0] * TURN
        self.start, self.corners = _lists(folder / "faces", "label", "label")
        self.level = _lists(folder / "cellLevel", "label")[0]
        self.owner = _lists(folder / "owner", "label")[0]
        cells = re.search(rb"nCells:\s*(\d+)", (folder / "owner").read_bytes()[:2000])
        if cells and len(self.level) != int(cells[1]):  # sealed cells were removed afterwards
            region = _lists(folder.parent / "cellToRegion", "label")[0]
            self.level = self.level[region == np.bincount(region).argmax()]
        text = (folder / "boundary").read_bytes().decode("latin-1")
        found = re.findall(r"(\w+)\s*\{[^{}]*?nFaces\s+(\d+);\s*startFace\s+(\d+);", text)
        self.patches = {n: (int(s), int(s) + int(k)) for n, k, s in found}

    def cut(self, axis: int, at: float) -> tuple[np.ndarray, np.ndarray]:
        """Where the faces cross the plane: (n, 2, 3) lines and the level of their cells."""
        d = self.points[:, axis] - at
        above = d[self.corners] > 0
        n = np.add.reduceat(above.astype(np.int32), self.start[:-1])
        count = np.diff(self.start)
        faces = np.flatnonzero((n > 0) & (n < count))
        if not len(faces):
            return np.zeros((0, 2, 3), np.float32), np.zeros(0, np.int16)
        size = count[faces]
        who = np.repeat(np.arange(len(faces)), size)
        i = np.arange(size.sum()) - np.repeat(np.cumsum(size) - size, size)
        first = self.start[faces][who]
        a, b = self.corners[first + i], self.corners[first + (i + 1) % size[who]]
        cross = (d[a] > 0) != (d[b] > 0)
        a, b, who = a[cross], b[cross], who[cross]
        t = (d[a] / (d[a] - d[b]))[:, None]
        p = self.points[a] + t * (self.points[b] - self.points[a])
        # going round a face the crossings come in pairs
        lines, level = p.reshape(-1, 2, 3), self.level[self.owner[faces[who[::2]]]]
        return lines.astype(np.float32), level.astype(np.int16)

    def skin(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The aircraft's surface as the solver sees it: points, triangles, cell edges."""
        tri, edges = [], []
        for name, (i, j) in self.patches.items():
            if not name.startswith("body") or i == j:
                continue
            start, count = self.start[i:j], np.diff(self.start[i : j + 1])
            for k in range(int(count.max())):
                s, n = start[count > k], count[count > k]
                edges.append(np.c_[self.corners[s + k], self.corners[s + (k + 1) % n]])
                if k >= 2:
                    tri.append(np.c_[self.corners[s], self.corners[s + k - 1], self.corners[s + k]])
        if not tri:
            return np.zeros((0, 3)), np.zeros((0, 3), int), np.zeros((0, 2), int)
        t, e = np.concatenate(tri), np.unique(np.sort(np.concatenate(edges), axis=1), axis=0)
        used, back = np.unique(t, return_inverse=True)
        return self.points[used], back.reshape(-1, 3), np.searchsorted(used, e)


def parts(folder: Path) -> list[Part]:
    found = sorted(folder.glob("processor[0-9]*/constant/polyMesh")) or [
        folder / "constant/polyMesh"
    ]
    if not (found[0] / "points").is_file():
        raise ValueError("the files of this mesh have been deleted; build it again")
    return [Part(p) for p in found]


def planes(mesh: list[Part], at: dict[str, float], half: bool) -> dict[str, np.ndarray]:
    """Cuts across the axes: ``x.pos``, ``x.level`` and so on."""
    out = {}
    for axis, v in at.items():
        i = AXES.index(axis)
        if half and i == 1:  # not along the symmetry plane's own faces, but through its cells
            v = max(abs(v), 1e-5)
        found = [p.cut(i, v) for p in mesh]
        out[f"{axis}.pos"] = np.concatenate([x for x, _ in found])
        out[f"{axis}.level"] = np.concatenate([x for _, x in found])
    return out


def skin(mesh: list[Part]) -> dict[str, np.ndarray]:
    found, n = [p.skin() for p in mesh], 0
    out = {"skin.pos": np.concatenate([p for p, _, _ in found]).astype(np.float32)}
    tri, edges = [], []
    for p, t, e in found:
        tri.append(t + n)
        edges.append(e + n)
        n += len(p)
    return out | {"skin.tri": np.concatenate(tri).astype(np.uint32),
                  "skin.edge": np.concatenate(edges).astype(np.uint32)}  # fmt: skip


def report(folder: Path) -> dict:
    """What the mesher and ``checkMesh`` say about the mesh."""
    text = lambda n: (folder / n).read_text(errors="replace") if (folder / n).is_file() else ""
    check, snappy = text("log.check"), text("log.snappy")

    def number(pattern: str):
        m = re.search(pattern, check)
        return float(m[1]) if m else None

    levels = re.findall(r"Cells per refinement level:\n((?:\s+\d+\s+\d+\n)+)", snappy)
    box = re.search(r"domain bounding box \(([^)]*)\) \(([^)]*)\)", check)
    lo, hi = (np.array(x.split(), float) * TURN for x in box.groups()) if box else ([], [])
    m = re.findall(r"^body\S*\s+(\d+)\s+([\d.]+)\s+(\S+)\s+(\S+)\s*$", snappy, re.M)
    edge = next(folder.glob("**/constant/polyMesh/level0Edge"), None)
    cube = re.search(rb"value\s+([\d.e+-]+);", edge.read_bytes()) if edge else None
    return {
        "cells": number(r"cells:\s+(\d+)"),
        "faces": float(m[-1][0]) if m else None,  # on the aircraft
        "skewness": number(r"Max skewness = ([\d.e+-]+)"),
        "non_orthogonality": number(r"non-orthogonality Max: ([\d.e+-]+)"),
        "aspect": number(r"Max aspect ratio = ([\d.e+-]+)"),
        "ok": "Mesh OK." in check,
        "complaints": [" ".join(x.split()) for x in re.findall(r"\*\*\*(.*)", check)][:5],
        "layers": float(m[-1][1]) if m else None,  # on average
        "layers_share": float(m[-1][3]) if m else None,  # [%] of the thickness asked for
        "levels": [int(x) for x in re.findall(r"\d+\s+(\d+)\n", levels[-1])] if levels else [],
        "cube": float(cube[1]) if cube else None,  # [m] size at level 0
        "domain": [np.minimum(lo, hi).tolist(), np.maximum(lo, hi).tolist()] if box else None,
    }


def pack(head: dict, arrays: dict[str, np.ndarray]) -> bytes:
    """The same kind of file as in ``picture``."""
    kinds = {"f": ("f4", "<f4"), "u": ("u4", "<u4"), "i": ("i2", "<i2")}
    data, at, listed = [], 0, {}
    for name, a in arrays.items():
        short, dtype = kinds[a.dtype.kind]
        raw = np.ascontiguousarray(a, dtype).tobytes()
        listed[name] = [short, at, int(a.size)]
        raw += b"\0" * (-len(raw) % 4)
        data.append(raw)
        at += len(raw)
    text = json.dumps(head | {"arrays": listed}).encode()
    text += b" " * (-len(text) % 4)
    return gzip.compress(np.uint32(len(text)).tobytes() + text + b"".join(data), 4)


def head_of(path: Path) -> dict:
    with gzip.open(path) as f:
        return json.loads(f.read(int(np.frombuffer(f.read(4), "<u4")[0])))


def draw(folder: Path, at: np.ndarray, half: bool, **info) -> bytes:
    """The whole picture of a mesh: three planes through ``at``, and the skin."""
    mesh = parts(folder)
    where = {a: float(v) for a, v in zip(AXES, at, strict=True)}
    head = {"half": half, "at": where, "folder": folder.name, "report": report(folder), **info,
            "key": (folder / "shape.txt").read_text()}  # fmt: skip
    arrays = planes(mesh, where, half) | skin(mesh)
    if (folder / "refined.npz").is_file():  # what was to be refined, and why
        with np.load(folder / "refined.npz") as f:
            arrays |= {f"found.{k}": f[k] for k in f.files}
    return pack(head, arrays)


def refined(grid: Grid, body: Body) -> dict[str, np.ndarray]:
    """What the settings pick on the skin: triangles that face the wind or look away from it (the
    wider angle without the narrower one) and the lines of the trailing edges."""
    out = {}
    for name, rear, list_ in (("front", False, grid.front), ("rear", True, grid.rear)):
        taken = np.zeros(len(body.tri), bool)
        for k, z in enumerate(sorted(list_, key=lambda z: z.angle)):
            hit = body.facing(z, rear) & ~taken
            taken |= hit
            out[f"{name}{k}"] = body.tri[hit].astype(np.float32)
    if grid.ends and len(body.ends):
        out["ends"] = body.ends.astype(np.float32)
    if grid.stall and (areas := body.stall(grid.stall)):
        out["stall"] = np.concatenate([z.seg for z in areas]).astype(np.float32)
    if grid.trailing:
        out["trail"] = body.lines[1].astype(np.float32)
    return out


def sketch(grid: Grid, body: Body) -> bytes:
    """Before there is a mesh: the skin with everything that will be refined, and the box."""
    a, n = domain(grid, body, False)
    box = np.sort(np.stack([a, a + n * grid.base / 1000]) * TURN, axis=0)
    arrays = {f"found.{k}": v for k, v in refined(grid, body).items()}
    arrays["body"] = body.tri.astype(np.float32)
    return pack({"box": box.tolist(), "base": grid.base}, arrays)
