"""What stands in the airflow: the bodies and components whose switch says so."""

from __future__ import annotations

import numpy as np

from . import hover
from .spec import Part, Spec
from .stl import Mesh


def part_solid(p: Part, sides: int = 32) -> np.ndarray:
    """A component as a closed body, (n, 3, 3) triangles with normals outwards: a cylinder along
    the thrust for motors and thrust units, a box for everything else."""
    if p.kind in ("motor", "thruster"):
        a = np.linspace(0, 2 * np.pi, sides, endpoint=False)
        ring = 0.5 * p.size[1] * np.stack([0 * a, np.cos(a), np.sin(a)], 1)
        x = p.axis
        y = np.cross(x, [0.0, 1.0, 0.0] if abs(x[1]) < 0.9 else [1.0, 0.0, 0.0])
        y /= np.linalg.norm(y)
        turn = np.stack([x, y, np.cross(x, y)], 1)
    else:
        ring = 0.5 * np.array([[0, 1, 1], [0, -1, 1], [0, -1, -1], [0, 1, -1]]) * p.size
        turn = p.turned
    ends = [ring + [s * 0.5 * p.size[0], 0, 0] for s in (-1, 1)]
    (r0, r1), n1 = ends, [np.roll(r, -1, 0) for r in ends]
    c0, c1 = (np.broadcast_to(r.mean(0), r.shape) for r in ends)
    tri = np.concatenate([
        np.stack([r0, n1[0], n1[1]], 1), np.stack([r0, n1[1], r1], 1),
        np.stack([c0, n1[0], r0], 1), np.stack([c1, r1, n1[1]], 1),
    ])  # fmt: skip
    volume = np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum()
    return (tri if volume > 0 else tri[:, ::-1]) @ turn.T + np.array(p.pos)


def standing_propeller(p: Part, blades: int = 2) -> np.ndarray:
    """A propeller that doesn't turn, as flat blades across the thrust line."""
    d = p.propeller.diameter
    x = p.axis
    y = np.cross(x, [0.0, 0.0, 1.0] if abs(x[2]) < 0.9 else [1.0, 0.0, 0.0])
    y /= np.linalg.norm(y)
    turn = np.stack([x, y, np.cross(x, y)], 1)  # blades along y
    box = p.model_copy(update={"kind": "ballast", "size": (0.012 * d, d, 0.09 * d),
                               "pos": (0.0, 0.0, 0.0), "rot": (0.0, 0.0, 0.0)})  # fmt: skip
    return part_solid(box) @ turn.T + p.hub()


def solids(spec: Spec, tilt: float | None = None) -> list[np.ndarray]:
    """The components in the airflow, with tilt mounts at an angle [deg]; None: as in wing flight,
    or in hover for an aircraft without a wing."""
    out = []
    for p in spec.parts:
        found = []
        if p.airflow and p.kind != "chase":
            found.append(part_solid(p))
        if p.propeller and p.propeller.airflow:
            found.append(standing_propeller(p))
        # (Its servo stays where it is.)
        out += [t if p.kind == "servo" else on_mount(spec, p, t, tilt) for t in found]
    return out


def on_mount(spec: Spec, p, tri: np.ndarray, tilt: float | None = None) -> np.ndarray:
    """Triangles of a part or body, turned with the tilt mount it belongs to."""
    if (m := hover.mount_of(spec, p)) is None:
        return tri
    if tilt is None:
        at = hover.tilts(spec)["wing" if spec.glides else "hover"]
        a = float(at[[x.id for x in hover.servos(spec)].index(hover.leader(spec, m).id)])
    else:
        a = float(np.radians(np.clip(tilt, m.low, m.high)))
    pivot = np.array(m.pos)
    turn = np.stack([hover.turned(e, m.turns, a) for e in np.eye(3)], 1)
    return (tri - pivot) @ turn.T + pivot


def bodies(spec: Spec) -> list[int]:
    """The bodies in the airflow. One that moves as a control surface always is."""
    moving = {s.body for s in spec.surfaces}
    return [i for i, b in enumerate(spec.bodies) if b.airflow or i in moving]


def triangles(spec: Spec, mesh: Mesh) -> np.ndarray:
    """Everything together, at neutral."""
    found = [on_mount(spec, spec.bodies[i], mesh.triangles(i)) for i in bodies(spec)]
    found += solids(spec)
    return np.concatenate(found) if found else np.zeros((0, 3, 3))


def even(spec: Spec, tolerance: float = 0.005) -> bool:
    """Has every component in the airflow its mirror image on the other side?"""
    box = [np.stack([t.min((0, 1)), t.max((0, 1))]) for t in solids(spec)]
    swap = lambda b: np.array([b[0] * [1, 0, 1] - b[1] * [0, 1, 0],
                               b[1] * [1, 0, 1] - b[0] * [0, 1, 0]])  # fmt: skip
    return all(any(np.abs(swap(b) - o).max() < tolerance for o in box) for b in box)


def mirrored(tri: np.ndarray, tolerance: float = 0.01) -> bool:
    """Is the skin the same left and right, up to a share of the size? Compares points spread
    evenly over it, since the two sides may be cut into other triangles."""
    from scipy.spatial import cKDTree

    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    rng, n = np.random.default_rng(0), 40000
    pick = rng.choice(len(tri), n, p=area / area.sum())
    a, b = np.sort(rng.random((2, n)), axis=0)[..., None]
    p = a * tri[pick, 0] + (b - a) * tri[pick, 1] + (1 - b) * tri[pick, 2]
    size = np.ptp(p, axis=0).max()
    spacing = 3 * np.sqrt(area.sum() / n)
    far, _ = cKDTree(p).query(p[::8] * [1, -1, 1])
    return bool(np.quantile(far, 0.995) < tolerance * size + spacing)


def choices(spec: Spec) -> list:
    """What differs from the normal choice, for the fingerprint of the shape."""
    kept = set(bodies(spec))
    out = [i for i in range(len(spec.bodies)) if i not in kept]
    seen = [t.round(4).tolist() for t in solids(spec)]
    return [out, seen] if out or seen else []
