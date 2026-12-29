"""What the flow looks like at one point of the wind tunnel, for the editor: pressure on the skin,
pressure and speed on cuts along the flow, and streamlines.

One file per point, ``cfd/flow/<point>.bin``, compressed with gzip. Inside: length of the header
(uint32), JSON header, then the arrays the header lists as ``name: [type, offset, count]``, all
little endian. Editor axes, metres. Pressure as coefficient (0: undisturbed, 1: full stop), speed
as a share of the wind's."""

from __future__ import annotations

import gzip
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class Patch:
    """Triangles with values at their corners."""

    pos: np.ndarray  # (n, 3)
    tri: np.ndarray  # (m, 3)
    cp: np.ndarray  # (n,)
    speed: np.ndarray  # (n,)


@dataclass
class Picture:
    iteration: int
    half: bool  # the other half is the mirror image
    skin: Patch
    cuts: list[Patch] = field(default_factory=list)
    # points, speed, and the side of the wing: 1 above, -1 below, 0 neither
    lines: list[tuple[np.ndarray, np.ndarray, int]] = field(default_factory=list)

    def pack(self, **info) -> bytes:
        head: dict = {"iteration": self.iteration, "half": self.half, **info, "arrays": {}}
        data, at = [], 0

        def put(name: str, a: np.ndarray, kind: str):
            nonlocal at
            raw = np.ascontiguousarray(a, dtype=kind).tobytes()
            head["arrays"][name] = [kind[1:], at, int(np.size(a))]
            raw += b"\0" * (-len(raw) % 4)
            data.append(raw)
            at += len(raw)

        def patch(name: str, p: Patch):
            put(f"{name}.pos", p.pos, "<f4")
            put(f"{name}.tri", p.tri, "<u4")
            for key in ("cp", "speed"):  # in thousandths
                put(f"{name}.{key}", np.clip(getattr(p, key) * 1000, -32000, 32000), "<i2")

        patch("skin", self.skin)
        for i, c in enumerate(self.cuts):
            patch(f"cut{i}", c)
        head["cuts"] = [float(np.median(c.pos[:, 1])) for c in self.cuts]
        if self.lines:
            put("lines.pos", np.concatenate([p for p, *_ in self.lines]), "<f4")
            put("lines.speed", np.concatenate([1000 * s for _, s, _ in self.lines]), "<i2")
            put("lines.start", np.cumsum([0, *(len(p) for p, *_ in self.lines)]), "<u4")
            put("lines.side", np.array([side for *_, side in self.lines]), "<i2")
        text = json.dumps(head).encode()
        text += b" " * (-len(text) % 4)
        return gzip.compress(np.uint32(len(text)).tobytes() + text + b"".join(data), 5)


def slug(point: str) -> str:
    """File name for the id of a point: "half s1+10 a-4 b0" -> "half_s1p10_am4_b0"."""
    return re.sub(r"[^a-z0-9]+", "_", point.lower().replace("+", "p").replace("-", "m"))


# ----------------------------------------------------------------------------- VTK files
def read_vtk(path: Path) -> dict[str, np.ndarray]:
    """The parts of a text file in the old VTK format that OpenFOAM writes."""
    text = path.read_text()
    out, marks = {}, list(re.finditer(r"^(POINTS|POLYGONS|LINES|\w+) (\d+) (\d+)(?: float)?$|^"
                                      r"(POINTS) (\d+) float$|^POINT_DATA.*$|^FIELD.*$",
                                      text, re.M))  # fmt: skip
    for m, after in zip(marks, [*marks[1:], None], strict=True):
        if m[0].startswith(("POINT_DATA", "FIELD")):
            continue
        values = np.array(text[m.end() : after.start() if after else None].split(), dtype=float)
        if m[4]:
            out["POINTS"] = values.reshape(-1, 3)
        elif m[1] in ("POLYGONS", "LINES"):
            out[m[1]] = values.astype(np.int64)
        else:
            out[m[1]] = values.reshape(int(m[3]), int(m[2])).squeeze()
    return out


def _lists(flat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Start and length of each entry in a list like ``4 a b c d 3 e f g``."""
    at, start = 0, []
    values = flat.tolist()
    while at < len(values):
        start.append(at + 1)
        at += values[at] + 1
    start = np.array(start, dtype=np.int64)
    return start, flat[start - 1]


def patch(d: dict, turn: np.ndarray, wind: float, box=None) -> Patch | None:
    """Triangles of a surface, those outside of ``box`` (lowest and highest corner) left out."""
    pos = d["POINTS"] * turn
    start, count = _lists(d["POLYGONS"])
    if box is not None and len(start):
        inside = np.all((pos >= box[0]) & (pos <= box[1]), axis=1)
        keep = np.minimum.reduceat(inside[d["POLYGONS"][_flat(start, count)]].astype(int),
                                   np.r_[0, np.cumsum(count)[:-1]]) > 0  # fmt: skip
        start, count = start[keep], count[keep]
    tri = []
    for k in range(2, int(count.max(initial=2))):  # polygons as fans
        s = start[count > k]
        tri.append(np.stack([d["POLYGONS"][s + j] for j in (0, k - 1, k)], axis=1))
    if not tri or not sum(map(len, tri)):
        return None
    used, inv = np.unique(np.concatenate(tri), return_inverse=True)
    speed = np.linalg.norm(d["U"][used], axis=1) / wind
    return Patch(pos[used], inv.reshape(-1, 3), d["p"][used] / (0.5 * wind**2), speed)


def _flat(start: np.ndarray, count: np.ndarray) -> np.ndarray:
    """All positions start[i] ... start[i] + count[i] - 1, one after the other."""
    ends = np.cumsum(count)
    return np.arange(ends[-1]) + np.repeat(start - np.r_[0, ends[:-1]], count)


def streamlines(d: dict, turn: np.ndarray, wind: float, box, fine: float, seeds=None) -> list:
    """Streamlines inside of ``box`` with as few points as their shape needs (error ``fine``).
    ``seeds``: the points they started from, and the side of each."""
    out = []
    start, count = _lists(d["LINES"])
    pos, speed = d["POINTS"] * turn, np.linalg.norm(d["U"], axis=1) / wind
    for s, n in zip(start, count, strict=True):
        ids = d["LINES"][s : s + n]
        p, side = pos[ids], 0
        if seeds is not None and len(p):  # every line contains its seed
            off = np.linalg.norm(p[:, None] - seeds[0][None], axis=2).min(0)
            side = int(seeds[1][off.argmin()])
        inside = np.flatnonzero(np.all((p >= box[0]) & (p <= box[1]), axis=1))
        if len(inside) < 8:
            continue
        runs = np.split(inside, np.flatnonzero(np.diff(inside) > 1) + 1)
        ids = ids[max(runs, key=len)]
        keep = _simplify(pos[ids], fine)
        if len(keep) > 2:
            out.append((pos[ids[keep]], speed[ids[keep]], side))
    return out


def _simplify(p: np.ndarray, tol: float) -> np.ndarray:
    """Points to keep so that the line stays within ``tol`` of the original (Douglas-Peucker)."""
    keep, todo = np.zeros(len(p), bool), [(0, len(p) - 1)]
    keep[[0, -1]] = True
    while todo:
        i, j = todo.pop()
        if j - i < 2:
            continue
        a, d = p[i], p[j] - p[i]
        q = p[i + 1 : j] - a
        t = np.clip((q @ d) / max(d @ d, 1e-30), 0, 1)
        off = np.linalg.norm(q - t[:, None] * d, axis=1)
        k = int(off.argmax())
        if off[k] > tol or j - i > 60:  # also enough points for the change of speed
            k = k if off[k] > tol else (j - i) // 2 - 1
            keep[i + 1 + k] = True
            todo += [(i, i + 1 + k), (i + 1 + k, j)]
    return np.flatnonzero(keep)
