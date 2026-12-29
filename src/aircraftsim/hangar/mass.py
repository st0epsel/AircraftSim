"""Volume, centre of gravity and inertia of bodies and parts, and their sum."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import ConvexHull

from .stl import is_closed


@dataclass
class MassItem:
    mass: float  # [kg]
    center: np.ndarray  # (3,) [m]
    inertia: np.ndarray  # (3, 3) about ``center`` [kg m^2]


def solid(verts: np.ndarray, faces: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Volume, centroid and inertia per unit mass (about the centroid) of a closed body: the sum
    over the tetrahedra between its triangles and a point."""
    ref = verts.mean(0)
    a, b, c = (verts[faces[:, i]] - ref for i in range(3))
    vol = np.einsum("ij,ij->i", a, np.cross(b, c)) / 6.0
    v = vol.sum()
    if abs(v) < 1e-15:
        raise ValueError("this body has no volume")
    mean = np.einsum("i,ij->j", vol, a + b + c) / 4.0 / v
    s = a + b + c
    # integral of x x^T over a tetrahedron with one corner in the origin
    xx = sum(np.einsum("i,ij,ik->jk", vol, p, p) for p in (a, b, c, s)) / 20.0 / v
    xx = xx - np.outer(mean, mean)
    return abs(v), ref + mean, np.trace(xx) * np.eye(3) - xx


def shell(verts: np.ndarray, faces: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Area, centroid and inertia per unit mass of the surface alone (a hollow print, a film)."""
    tri = verts[faces]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    s = area.sum()
    mean = area @ tri.mean(1) / s
    p = tri - mean
    total = p.sum(1)
    xx = np.einsum("i,ikj,ikl->jl", area, p, p) + np.einsum("i,ij,il->jl", area, total, total)
    xx = xx / 12.0 / s
    return s, mean, np.trace(xx) * np.eye(3) - xx


def body_properties(verts: np.ndarray, faces: np.ndarray, hollow: bool = False) -> dict:
    """Geometry of one body; an open one counts as its convex hull."""
    closed = is_closed(faces)
    if hollow:
        area, center, inertia = shell(verts, faces)
        volume = solid(verts, faces)[0] if closed else 0.0
    else:
        v, f = verts, faces
        if not closed:
            hull = ConvexHull(verts)
            v, f = hull.points, _outward(hull)
        volume, center, inertia = solid(v, f)
        area = shell(verts, faces)[0]
    return {"volume": volume, "area": area, "center": center, "inertia": inertia, "closed": closed}


def by_material(volume: float, area: float, density: float, wall: float, fill: float):
    """Weights [kg] of the skin and of what fills the inside. A skin can't have more volume than
    the body."""
    skin = min(area * wall, volume)
    return density * skin, density * fill * (volume - skin)


def body_item(body, verts: np.ndarray, faces: np.ndarray) -> MassItem:
    """Weight, centre and inertia of a body as described in the spec (``spec.Body``)."""
    if not body.computed:
        p = body_properties(verts, faces, hollow=body.hollow)
        return MassItem(body.mass, p["center"], p["inertia"] * body.mass)
    core, skin = (body_properties(verts, faces, hollow=h) for h in (False, True))
    m = by_material(core["volume"], core["area"], body.density, body.wall, body.fill)
    items = [
        MassItem(k, p["center"], p["inertia"] * k) for k, p in zip(m, (skin, core), strict=True)
    ]
    return total(items) if sum(m) > 0 else MassItem(0.0, core["center"], np.zeros((3, 3)))


def _outward(hull: ConvexHull) -> np.ndarray:
    f = hull.simplices.copy()
    p = hull.points
    n = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
    flip = np.einsum("ij,ij->i", n, hull.equations[:, :3]) < 0
    f[flip] = f[flip][:, ::-1]
    return f


def box(mass: float, center, size, turned=None) -> MassItem:
    """A solid block, for electronics. ``turned``: rotation matrix."""
    x, y, z = np.square(np.asarray(size, float))
    j = mass / 12.0 * np.diag([y + z, x + z, x + y])
    if turned is not None:
        j = turned @ j @ turned.T
    return MassItem(mass, np.asarray(center, float), j)


def total(items: list[MassItem]) -> MassItem:
    """Everything together, by the parallel-axis theorem."""
    m = sum(i.mass for i in items)
    if m <= 0:
        raise ValueError("nothing has a weight yet")
    center = sum(i.mass * i.center for i in items) / m
    j = np.zeros((3, 3))
    for i in items:
        r = i.center - center
        j += i.inertia + i.mass * (r @ r * np.eye(3) - np.outer(r, r))
    return MassItem(m, center, j)
