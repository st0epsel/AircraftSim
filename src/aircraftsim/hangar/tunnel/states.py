"""The flow of a finished point as the start of another one: at another speed, or on another mesh.

OpenFOAM keeps a value per cell for each field. ``read`` gets them, ``carry`` brings them to the
cells of another mesh, and the solver writes them back with the boundary values of the new point.
Only the start changes, never the equations, so an error made here is gone at the end."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

#: How the fields grow with the speed at the same angle, if friction didn't matter.
POWER = {"U": 1, "p": 2, "k": 2, "omega": 1, "nut": 1, "phi": 1}
FIELDS = ("U", "p", "k", "omega", "nut")
NEAREST = 4  # cells that a value is taken from

_LIST = rb"nonuniform\s+List<(scalar|vector)>\s*(\d+)\s*\("


def read(path: Path, cells: int | None = None) -> np.ndarray:
    """The values in the cells: (n,) or (n, 3)."""
    raw = path.read_bytes()
    m = re.search(rb"internalField\s+" + _LIST, raw)
    if m:
        width = 3 if m[1] == b"vector" else 1
        out = np.frombuffer(raw, "<f8", int(m[2]) * width, m.end())
        return out.reshape(-1, 3) if width == 3 else out
    m = re.search(rb"internalField\s+uniform\s+([^;]+);", raw)
    if not m or cells is None:
        raise ValueError(f"{path.name}: no values")
    value = np.array([float(x) for x in m[1].strip(b"( )").split()])
    return np.tile(value, (cells, 1)) if len(value) == 3 else np.full(cells, value[0])


def written(values: np.ndarray) -> bytes:
    """Values the way a field file in binary format holds them."""
    kind = b"vector" if values.ndim == 2 else b"scalar"
    data = np.ascontiguousarray(values, "<f8").tobytes()
    return b"nonuniform List<" + kind + b"> \n%d\n(" % len(values) + data + b")"


def scale(path: Path, target: Path, factor: float):
    """Copy a field with all its values multiplied, those at the boundary as well."""
    raw, out, at = path.read_bytes(), [], 0
    for m in re.finditer(_LIST, raw):
        if m.start() < at:  # inside of the numbers of the list before
            continue
        n = int(m[2]) * (3 if m[1] == b"vector" else 1)
        out += [raw[at : m.end()], (np.frombuffer(raw, "<f8", n, m.end()) * factor).tobytes()]
        at = m.end() + 8 * n
    target.write_bytes(b"".join([*out, raw[at:]]))


def centres(mesh: Path) -> np.ndarray:
    """Middle of every cell of a part of a mesh (its folder ``polyMesh``), in case axes."""
    from .grid import _lists

    file = mesh / "centres.npy"
    if file.is_file() and file.stat().st_mtime >= (mesh / "owner").stat().st_mtime:
        return np.load(file)
    points = _lists(mesh / "points", "vector")[0]
    start, corners = _lists(mesh / "faces", "label", "label")
    owner, neighbour = _lists(mesh / "owner", "label")[0], _lists(mesh / "neighbour", "label")[0]
    face = np.add.reduceat(points[corners], start[:-1]) / np.diff(start)[:, None]
    cell = np.concatenate([owner, neighbour])
    sides = np.concatenate([face, face[: len(neighbour)]])
    n = int(owner.max()) + 1
    count = np.bincount(cell, minlength=n)
    out = np.stack([np.bincount(cell, x, n) / count for x in sides.T], axis=1)
    np.save(file, out)
    return out


def carry(source: list[tuple[Path, Path]], half: bool, targets: list[Path]) -> list[dict]:
    """Values for the cells of other meshes. ``source``: folders (polyMesh, fields) of all parts;
    ``half``: they cover y > 0 only. Each new cell takes the values of the nearest old ones, the
    closer the more. That also gives something sensible where there was no air before."""
    from scipy.spatial import cKDTree

    at = [centres(mesh) for mesh, _ in source]
    values = {n: np.concatenate([read(f / n, len(x)) for (_, f), x in zip(source, at, strict=True)])
              for n in FIELDS}  # fmt: skip
    tree, out = cKDTree(np.concatenate(at)), []
    for mesh in targets:
        p = centres(mesh)
        there = p.copy()
        left = half & (p[:, 1] < 0)
        there[left, 1] *= -1
        d, i = tree.query(there, k=NEAREST, workers=-1)
        w = 1 / np.maximum(d, 1e-9) ** 2
        w /= w.sum(1, keepdims=True)
        new = {}
        for n, v in values.items():
            new[n] = np.einsum("ij,ij...->i...", w, v[i])
        new["U"][left, 1] *= -1
        out.append(new)
    return out
