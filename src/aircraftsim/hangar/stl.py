"""Read STL files, find the bodies in them and bring them into the editor's axes.

An STL file is a bare list of triangles: no units, no axes and, in the binary format, no names.
Bodies are found as connected pieces of surface."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

UNITS = {"mm": 1e-3, "cm": 1e-2, "m": 1.0, "in": 0.0254}
AXES = ("+x", "-x", "+y", "-y", "+z", "-z")
MAX_TRIANGLES = 3_000_000


@dataclass
class Mesh:
    """Several closed (or open) bodies: ``faces[start[i]:start[i + 1]]`` belong to body i."""

    verts: np.ndarray  # (V, 3)
    faces: np.ndarray  # (F, 3)
    start: np.ndarray  # (bodies + 1,)
    names: list[str]

    def __len__(self) -> int:
        return len(self.names)

    def body(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        """Vertices and faces of one body, renumbered."""
        f = self.faces[self.start[i] : self.start[i + 1]]
        used, inv = np.unique(f, return_inverse=True)
        return self.verts[used], inv.reshape(f.shape)

    def triangles(self, i: int) -> np.ndarray:
        """(n, 3, 3) corner points of one body."""
        return self.verts[self.faces[self.start[i] : self.start[i + 1]]]

    def save(self, path: Path):
        np.savez_compressed(
            path, verts=self.verts.astype(np.float32), faces=self.faces.astype(np.int32),
            start=self.start, names=np.array(self.names),
        )  # fmt: skip

    @staticmethod
    def load(path: Path) -> Mesh:
        with np.load(path, allow_pickle=False) as d:
            return Mesh(
                d["verts"].astype(float), d["faces"].astype(int), d["start"],
                [str(n) for n in d["names"]],
            )  # fmt: skip


def read_stl(data: bytes, name: str = "body") -> list[tuple[str, np.ndarray]]:
    """Binary or ASCII STL -> [(name of the solid, (n, 3, 3) triangles)]."""
    if len(data) >= 84:
        n = int.from_bytes(data[80:84], "little")
        if len(data) == 84 + 50 * n or (n and not data[:5].lower().startswith(b"solid")):
            if n > 100 * len(data) or b"facet" in data[:2000]:
                raise ValueError(f"{name}: this is not an STL file")
            if len(data) < 84 + 50 * n:
                raise ValueError(f"{name}: the file is cut off ({n} triangles announced)")
            if n > MAX_TRIANGLES:
                raise ValueError(f"{name}: {n} triangles, the limit is {MAX_TRIANGLES}")
            raw = np.frombuffer(data, np.uint8, 50 * n, 84).reshape(n, 50)
            tri = np.frombuffer(raw[:, 12:48].tobytes(), "<f4").reshape(n, 3, 3)
            return _checked([(name, tri.astype(float))], name)
    text = data.decode("ascii", "replace")
    if "facet" not in text:
        raise ValueError(f"{name}: this is not an STL file")
    out = []
    for m in re.finditer(r"solid([^\n]*)\n(.*?)endsolid", text, re.S):
        nums = re.findall(r"vertex\s+(\S+)\s+(\S+)\s+(\S+)", m[2])
        if nums and len(nums) % 3 == 0:
            title = m[1].strip()
            out.append((title or name, np.array(nums, dtype=float).reshape(-1, 3, 3)))
    if len(out) == 1:
        out = [(name, out[0][1])]
    return _checked(out, name)


def _checked(solids, name):
    solids = [(n, t) for n, t in solids if len(t)]
    if not solids:
        raise ValueError(f"{name}: no triangles in this file")
    if not all(np.all(np.isfinite(t)) for _, t in solids):
        raise ValueError(f"{name}: some coordinates are not numbers")
    return solids


def split(tri: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Connected bodies of a triangle soup as (vertices, faces), in file order.

    Faces are connected across shared edges. Bodies that touch can share an edge: then more than
    two faces meet there, and because a body's faces follow each other in the file, they are
    paired up in file order."""
    size = float(np.ptp(tri.reshape(-1, 3), axis=0).max()) or 1.0
    keys = np.round(tri.reshape(-1, 3) / (size * 1e-6)).astype(np.int64)
    _, first, inv = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    verts, faces = tri.reshape(-1, 3)[first], inv.reshape(-1, 3)
    ok = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 2] != faces[:, 0])
    faces = faces[ok]
    n = len(faces)
    if not n:
        return []
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    owner = np.tile(np.arange(n), 3)
    order = np.lexsort((owner, edges[:, 1], edges[:, 0]))
    edges, owner = edges[order], owner[order]
    new = np.r_[True, np.any(edges[1:] != edges[:-1], axis=1)]
    rank = np.arange(len(edges)) - np.maximum.accumulate(np.where(new, np.arange(len(edges)), 0))
    pair = np.flatnonzero((rank % 2 == 1) & ~new)  # 2nd, 4th, ... face on an edge
    graph = coo_matrix((np.ones(len(pair)), (owner[pair - 1], owner[pair])), shape=(n, n))
    k, label = connected_components(graph, directed=False)
    firsts = np.full(k, n)
    np.minimum.at(firsts, label, np.arange(n))
    out = []
    for i in np.argsort(firsts):
        f = faces[label == i]
        used, inv = np.unique(f, return_inverse=True)
        out.append((verts[used], inv.reshape(f.shape)))
    return out


def is_closed(faces: np.ndarray) -> bool:
    """Every edge is used exactly once in each direction."""
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    k = int(faces.max()) + 1
    fwd, back = np.sort(e[:, 0] * k + e[:, 1]), np.sort(e[:, 1] * k + e[:, 0])
    return bool(np.array_equal(fwd, back))


# ------------------------------------------------------------------- units and axes
def _unit(axis: str) -> np.ndarray:
    v = np.zeros(3)
    v["xyz".index(axis[1])] = 1.0 if axis[0] == "+" else -1.0
    return v


def rotation(forward: str, up: str) -> np.ndarray:
    """Matrix from file axes to editor axes (x forward, y right, z down)."""
    if forward not in AXES or up not in AXES or forward[1] == up[1]:
        raise ValueError("forward and up have to be two different axes")
    x, z = _unit(forward), -_unit(up)
    return np.stack([x, np.cross(z, x), z])


def suggest_axes(tri: np.ndarray) -> dict:
    """Guess unit, forward and up: an aircraft is widest across the span and flattest upwards,
    its wing tips sit further back and higher than the middle, and the wing (most of the area)
    is ahead of the middle of the length."""
    p = tri.reshape(-1, 3)
    lo, hi = p.min(0), p.max(0)
    ext = hi - lo
    span, up = int(np.argmax(ext)), int(np.argmin(ext))
    if span == up:
        span, up = 0, 2
    fwd = 3 - span - up
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    c = tri.mean(1)
    out = np.abs(c[:, span] - (lo + hi)[span] / 2) / (ext[span] / 2 + 1e-12)
    mean = lambda m, k: np.average(c[m, k], weights=area[m] + 1e-15)
    tip, mid = out > 0.75, out < 0.35
    if not tip.any() or not mid.any():
        tip, mid = out >= np.median(out), out <= np.median(out)
    back = mean(tip, fwd) - mean(mid, fwd)
    if abs(back) < 0.08 * ext[fwd]:  # straight wing: the area centre is ahead of the middle
        back = (lo + hi)[fwd] / 2 - mean(np.ones(len(c), bool), fwd)
    high = mean(tip, up) - mean(mid, up)
    if abs(high) < 0.05 * ext[up]:  # no dihedral: fins stick up, so the area centre is low
        high = (lo + hi)[up] / 2 - mean(np.ones(len(c), bool), up)
    s = float(ext.max())
    unit = "mm" if s > 100 else "cm" if s > 20 else "m"
    sign = lambda v: "+" if v >= 0 else "-"
    return {"unit": unit, "forward": f"{sign(-back)}{'xyz'[fwd]}", "up": f"{sign(high)}{'xyz'[up]}"}


def assemble(files: list[tuple[str, bytes]], unit: str, forward: str, up: str) -> Mesh:
    """All bodies of the files in editor axes, origin at the foremost point on the symmetry
    plane, halfway between the highest and the lowest point."""
    verts, faces, start, names, n_v = [], [], [0], [], 0
    rot = rotation(forward, up) * UNITS[unit]
    for file_name, data in files:
        stem = Path(file_name).stem
        for solid, tri in read_stl(data, stem):
            bodies = split(tri)
            for k, (v, f) in enumerate(bodies):
                names.append(solid if len(bodies) == 1 else f"{solid} {k + 1}")
                verts.append(v @ rot.T)
                faces.append(f + n_v)
                n_v += len(v)
                start.append(start[-1] + len(f))
    v, f = np.concatenate(verts), np.concatenate(faces)
    lo, hi = v.min(0), v.max(0)
    # Models are drawn about their symmetry plane; if not about y = 0, then about their middle.
    y0 = 0.0 if abs(lo[1] + hi[1]) < 0.02 * (hi[1] - lo[1]) else (lo[1] + hi[1]) / 2
    v = v - np.array([hi[0], y0, (lo[2] + hi[2]) / 2])
    return Mesh(v, f, np.array(start), names)


def render_buffers(mesh: Mesh, crease_deg: float = 32.0) -> bytes:
    """Mesh for the browser: per triangle corner position and normal (float32, little endian),
    smoothed across edges flatter than ``crease_deg``."""
    v, f = mesh.verts, mesh.faces
    tri = v[f]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    length = np.linalg.norm(n, axis=1, keepdims=True)
    unit = n / np.maximum(length, 1e-30)
    # Sum the (area-weighted) normals of the faces around each vertex that are nearly parallel.
    corner_v, corner_f = f.ravel(), np.repeat(np.arange(len(f)), 3)
    order = np.argsort(corner_v, kind="stable")
    cv, cf = corner_v[order], corner_f[order]
    out = np.zeros((len(cv), 3))
    first = np.searchsorted(cv, cv, "left")
    count = np.searchsorted(cv, cv, "right") - first
    limit = np.cos(np.radians(crease_deg))
    for k in range(int(min(count.max(), 64))):
        has = np.flatnonzero(count > k)
        other = cf[first[has] + k]
        near = np.sum(unit[cf[has]] * unit[other], 1) > limit
        out[has[near]] += n[other[near]]
    out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-30)
    normals = np.empty_like(out)
    normals[order] = out
    return np.concatenate([tri.reshape(-1, 3), normals], axis=1).astype("<f4").tobytes()
