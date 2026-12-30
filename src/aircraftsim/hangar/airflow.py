"""What stands in the airflow: bodies, and components that stick out of them or whose switch says
so (docs/concepts/aircraft-editor.md, section 3)."""

from __future__ import annotations

import hashlib

import numpy as np

from . import hover
from .spec import Part, Spec
from .stl import Mesh

SHAPELESS = ("chase", "weight")  # a place to look from, and a weight that isn't a thing
DEEP = 1e-3  # [m] what sticks out less doesn't count
SHARE = 0.05  # of its surface has to be outside


def part_solid(p: Part, sides: int = 32) -> np.ndarray:
    """A component as a closed body, (n, 3, 3) triangles with normals outwards: a cylinder along
    the thrust for motors and thrust units, a pin along its axis for a tilt mount, a box for
    everything else. (``shapes.js`` draws the same.)"""
    long = p.size[0]
    if p.kind in ("motor", "thruster", "tilt"):
        a = np.linspace(0, 2 * np.pi, sides, endpoint=False)
        x, wide = p.axis, p.size[1]
        if p.kind == "tilt":
            x = np.array(p.turns) / np.linalg.norm(p.turns)
            long, wide = 1.6 * max(p.size), 0.44 * max(p.size)
        ring = 0.5 * wide * np.stack([0 * a, np.cos(a), np.sin(a)], 1)
        y = np.cross(x, [0.0, 1.0, 0.0] if abs(x[1]) < 0.9 else [1.0, 0.0, 0.0])
        y /= np.linalg.norm(y)
        turn = np.stack([x, y, np.cross(x, y)], 1)
    else:
        ring = 0.5 * np.array([[0, 1, 1], [0, -1, 1], [0, -1, -1], [0, 1, -1]]) * p.size
        turn = p.turned
    ends = [ring + [s * 0.5 * long, 0, 0] for s in (-1, 1)]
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


# --------------------------------------------------------------- which components stick out
def _crossings(q: np.ndarray, tri: np.ndarray, k: int) -> np.ndarray:
    """How often a ray from each point along axis ``k`` leaves the body, minus how often it
    enters it: 0 outside, whatever the triangles look like."""
    u, v = (k + 1) % 3, (k + 2) % 3
    low, high = tri.min(1), tri.max(1)
    near = (high[:, k] >= q[:, k].min()) & np.all(
        [(high[:, i] >= q[:, i].min()) & (low[:, i] <= q[:, i].max()) for i in (u, v)], axis=0
    )
    t = tri[near]
    if not len(t):
        return np.zeros(len(q), int)
    # Twice the areas of the point with each side, seen along the ray.
    x, y = (t[None, :, :, i] - q[:, None, None, i] for i in (u, v))
    w = np.stack([x[..., i] * y[..., j] - x[..., j] * y[..., i]
                  for i, j in ((1, 2), (2, 0), (0, 1))], -1)  # fmt: skip
    whole = w.sum(-1)
    hit = (np.all(w >= 0, -1) | np.all(w <= 0, -1)) & (np.abs(whole) > 1e-18)
    at = np.einsum("pti,ti->pt", w, t[:, :, k]) / np.where(hit, whole, 1.0)
    return np.where(hit & (at > q[:, None, k]), np.sign(whole), 0).sum(1).astype(int)


def inside(q: np.ndarray, tri: np.ndarray) -> np.ndarray:
    """Which points lie in a body, by the majority of three rays (a gap in the skin fools one)."""
    out, (low, high) = np.zeros(len(q), bool), (tri.min((0, 1)), tri.max((0, 1)))
    near = np.flatnonzero(((q >= low) & (q <= high)).all(1))
    if len(near):
        out[near] = np.sum([_crossings(q[near], tri, k) != 0 for k in range(3)], axis=0) >= 2
    return out


def _points(tri: np.ndarray, n: int = 400) -> np.ndarray:
    """Points spread over the surface of a component, ``DEEP`` below it."""
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(cross, axis=1)
    rng = np.random.default_rng(0)
    pick = np.searchsorted(np.cumsum(area) / area.sum(), (np.arange(n) + 0.5) / n)
    pick = np.minimum(pick, len(tri) - 1)
    a, b = np.sort(rng.random((2, n)), axis=0)[..., None]
    p = a * tri[pick, 0] + (b - a) * tri[pick, 1] + (1 - b) * tri[pick, 2]
    return p - DEEP * cross[pick] / area[pick, None]


_shares: dict[tuple[str, bytes], float] = {}


def shares(spec: Spec, mesh: Mesh | None) -> dict[str, float]:
    """The share of its surface that is outside of all bodies, for every component with a shape.
    Kept per component, so that moving one only looks at that one again."""
    skin, key = None, ""
    if mesh is not None and len(mesh):
        h = hashlib.sha1(mesh.verts.astype(np.float32).tobytes())
        held = [i for i in bodies(spec) if spec.bodies[i].role != "pin"]
        turned = [np.round(on_mount(spec, spec.bodies[i], np.eye(3)[None]), 5) for i in held
                  if spec.bodies[i].mount]  # fmt: skip
        h.update(repr((held, [t.tolist() for t in turned])).encode())
        key = h.hexdigest()
    out = {}
    for p in spec.parts:
        if p.kind in SHAPELESS:
            continue
        if not key:
            out[p.id] = 1.0  # there is nothing it could be in
            continue
        tri = _placed(spec, p, part_solid(p))
        mine = (key, tri.astype(np.float32).tobytes())
        if mine not in _shares:
            if skin is None:
                skin = [on_mount(spec, spec.bodies[i], mesh.triangles(i)) for i in held]
            q = _points(tri)
            within = np.zeros(len(q), bool)
            for t in skin:
                within[~within] = inside(q[~within], t)
            while len(_shares) > 2000:
                _shares.pop(next(iter(_shares)), None)
            _shares[mine] = float(1 - within.mean())
        out[p.id] = _shares[mine]
    return out


def counted(spec: Spec, mesh: Mesh | None) -> dict[str, float]:
    """The components in the airflow, and the share of each that sticks out."""
    known = shares(spec, mesh)
    free = [p for p in spec.parts if p.id in known and p.airflow is None]
    box = {p.id: _box(_placed(spec, p, part_solid(p))) for p in free}
    out = {p.id for p in free if known[p.id] > SHARE}
    # Its mirror image goes the same way, or the wind tunnel would need the whole aircraft.
    for p in free:
        if p.id not in out and any(
            q.id in out and q.kind == p.kind and np.abs(_flip(box[q.id]) - box[p.id]).max() < 5e-3
            for q in free
        ):
            out.add(p.id)
    out |= {p.id for p in spec.parts if p.id in known and p.airflow}
    return {p.id: known[p.id] for p in spec.parts if p.id in out}


def _box(tri: np.ndarray) -> np.ndarray:
    return np.stack([tri.min((0, 1)), tri.max((0, 1))])


def _flip(b: np.ndarray) -> np.ndarray:
    """The box on the other side of the aircraft."""
    return np.array([[b[0, 0], -b[1, 1], b[0, 2]], [b[1, 0], -b[0, 1], b[1, 2]]])


def _placed(spec: Spec, p: Part, tri: np.ndarray, tilt: float | None = None) -> np.ndarray:
    """(A servo stays where it is while its mount turns.)"""
    return tri if p.kind == "servo" else on_mount(spec, p, tri, tilt)


def solids(spec: Spec, mesh: Mesh | None, tilt: float | None = None) -> dict[str, np.ndarray]:
    """The components in the airflow, id -> triangles (a standing propeller: "<id> propeller"),
    with tilt mounts at an angle [deg]; None: as in wing flight, or in hover for an aircraft
    without a wing."""
    out, here = {}, counted(spec, mesh)
    for p in spec.parts:
        if p.id in here:
            out[p.id] = _placed(spec, p, part_solid(p), tilt)
        if p.propeller and p.propeller.airflow:
            out[f"{p.id} propeller"] = _placed(spec, p, standing_propeller(p), tilt)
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
    found += solids(spec, mesh).values()
    return np.concatenate(found) if found else np.zeros((0, 3, 3))


def even(spec: Spec, mesh: Mesh | None, tolerance: float = 0.005) -> bool:
    """Has every component in the airflow its mirror image on the other side?"""
    box = [_box(t) for t in solids(spec, mesh).values()]
    return all(any(np.abs(_flip(b) - o).max() < tolerance for o in box) for b in box)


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


def choices(spec: Spec, mesh: Mesh | None, found: bool = True) -> list:
    """What differs from the bodies alone, for the fingerprint of the shape. ``found``: with the
    components that stick out by themselves, not only those that were switched on."""
    kept = set(bodies(spec))
    out = [i for i in range(len(spec.bodies)) if i not in kept]
    if not found:
        spec = bare(spec)
    seen = [t.round(4).tolist() for t in solids(spec, mesh).values()]
    return [out, seen] if out or seen else []


def bare(spec: Spec) -> Spec:
    """Without the components that weren't switched on."""
    off = lambda p: p if p.airflow else p.model_copy(update={"airflow": False})
    return spec.model_copy(update={"parts": [off(p) for p in spec.parts]})


def left_out(spec: Spec, mesh: Mesh | None) -> list[dict]:
    """The components that the wind tunnel doesn't get, and why."""
    here, known, out = counted(spec, mesh), shares(spec, mesh), []
    for p in spec.parts:
        if p.kind == "weight":
            why = "weight only, it has no shape"
        elif p.kind == "chase":
            why = "not a real part"
        elif p.id in here:
            why = ""
        elif p.airflow is False:
            why = "switched off"
        else:
            why = "inside"
            if known[p.id] >= 0.005:
                why += f", only {100 * known[p.id]:.0f} % of it sticks out"
        if why:
            out.append({"id": p.id, "name": p.name, "why": why})
        if p.propeller and not p.propeller.airflow:
            out.append({"id": p.id, "name": p.propeller.name, "why": "a turning propeller"})
    return out
