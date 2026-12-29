"""Control surfaces cut out of closed bodies and turned as solids: docs/concepts/aircraft-editor.md.

A surface that is only drawn on a wing becomes a part of its own: cut along the hinge and at right
angles to it at both ends. So its side faces stay in their planes when it turns, and the gap beside
them is the same at every deflection. The hinge itself is closed, as with tape or foam: what opens
on one side of it is filled by the shape that the cut face sweeps through.

The exact cutting and joining is done by the library Manifold (extra ``editor``)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .surfaces import hinge_axis

STEP = np.radians(4.0)  # of the round part at the hinge
FAR = 100.0  # [m] beyond every model
CRUMB = 0.02  # a piece beside the surface smaller than this share of the wing isn't left standing


class SolidError(ValueError):
    """The body can't be cut; the message says why."""


def _library():
    try:
        import manifold3d
    except ImportError:
        raise SolidError(
            "cutting control surfaces needs Manifold: uv sync --extra editor"
        ) from None
    return manifold3d


def solid(tri: np.ndarray, name: str = "the body"):
    """Triangles (n, 3, 3) as a solid, turned right side out. ``SolidError`` if it isn't closed."""
    _library()
    v, f = np.unique(np.round(np.asarray(tri, float).reshape(-1, 3), 7), axis=0,
                     return_inverse=True)  # fmt: skip
    f = f.reshape(-1, 3)
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]
    volume = np.einsum("ij,ij->i", v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]])).sum()
    if volume < 0:
        f = f[:, ::-1]
    out = _made(v, f)
    if out is None or out.is_empty():
        raise SolidError(f"{name} isn't a closed body, so no control surface can be cut out of it")
    return out


def _made(v: np.ndarray, f: np.ndarray):
    """The library's solid, or None if it refuses: by an error or, in version 3, by its status."""
    m3 = _library()
    try:
        out = m3.Manifold(m3.Mesh64(v, np.ascontiguousarray(f).astype(np.uint64)))
    except getattr(m3, "ManifoldError", ValueError):
        return None
    return out if out.status() == m3.Error.NoError else None


def triangles(body) -> np.ndarray:
    m = body.to_mesh64()
    return np.asarray(m.vert_properties)[:, :3][np.asarray(m.tri_verts).astype(np.int64)]


@dataclass
class Frame:
    """Where a control surface sits: along the hinge, backwards, and across the skin."""

    a: np.ndarray
    along: np.ndarray
    back: np.ndarray
    up: np.ndarray
    length: float

    @classmethod
    def of(cls, hinge) -> Frame:
        a, b = np.array(hinge, float)
        u = hinge_axis(a, b)
        if (b - a) @ u < 0:
            a, b = b, a
        back = np.array([-1.0, 0, 0]) + u[0] * u
        size = np.linalg.norm(back)
        if size < 0.2:
            raise SolidError("the hinge line runs along the flight direction")
        return cls(a, u, back / size, np.cross(u, back / size), float(np.linalg.norm(b - a)))

    def local(self, p: np.ndarray) -> np.ndarray:
        """(along, back, up) of points."""
        return (np.asarray(p) - self.a) @ np.stack([self.along, self.back, self.up], axis=1)

    def box(self, lo, hi):
        """The solid between two corners given in these directions."""
        lo, hi = np.array(lo, float), np.array(hi, float)
        turn = np.stack([self.along, self.back, self.up, self.a], axis=1)
        return _library().Manifold.cube(tuple(hi - lo)).translate(tuple(lo)).transform(turn)

    def turn(self, body, rad: float):
        """Turned about the hinge, positive as in ``surfaces.hinge_axis``."""
        return body.transform(np.column_stack([*self._matrix(rad)]))

    def _matrix(self, rad: float):
        u, c, s = self.along, np.cos(rad), np.sin(rad)
        k = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
        r = c * np.eye(3) + s * k + (1 - c) * np.outer(u, u)
        return (*r.T, self.a - r @ self.a)


@dataclass
class Cut:
    """One body with its drawn control surfaces taken out."""

    rest: object  # the wing with the recesses
    flaps: dict = field(default_factory=dict)  # id -> (Frame, solid, rim), all undeflected

    def turned(self, degrees: dict[str, float]) -> np.ndarray:
        """Everything as one closed body with the surfaces at these angles."""
        parts = [self.rest]
        for i, (frame, flap, rim) in self.flaps.items():
            rad = np.radians(degrees.get(i, 0.0))
            parts.append(frame.turn(flap, rad) if rad else flap)
            if rad:
                parts += _sweep(frame, rim, 0.0, rad)
        whole = _library().Manifold.batch_boolean(parts, _library().OpType.Add)
        return triangles(whole.simplify(2e-6))

    def shown(self) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """The parts for a picture in which they move: each surface with a round front."""
        m3, out = _library(), {}
        for i, (frame, flap, rim) in self.flaps.items():
            nose = [*_sweep(frame, rim, 0.0, np.pi / 2), *_sweep(frame, rim, 0.0, -np.pi / 2)]
            out[i] = triangles(m3.Manifold.batch_boolean([flap, *nose], m3.OpType.Add))
        return triangles(self.rest), out


def _sweep(frame: Frame, rim: np.ndarray, start: float, stop: float) -> list:
    """What the cut face above and below the hinge line passes through between two angles.
    ``rim``: its outline (along, up), in two rows of points: upper and lower side."""
    out = []
    n = max(1, int(np.ceil(abs(stop - start) / STEP)))
    angles = np.linspace(start, stop, n + 1)
    for side in rim:
        s, r = side[:, 0], side[:, 1]
        if len(s) < 2 or np.abs(r).max() < 1e-6:
            continue
        r = np.where(np.abs(r) < 1e-7, np.sign(r.sum()) * 1e-7, r)
        # Turning about ``along`` takes ``up`` to -``back`` x sin: see hinge_axis.
        ring = np.stack([np.stack([s, -np.sin(t) * r, np.cos(t) * r], 1) for t in angles])
        axis = np.stack([s, 0 * s, 0 * s], 1)
        m = len(s)
        v = np.concatenate([axis, ring.reshape(-1, 3)])
        at = lambda i, j: m + i * m + j  # noqa: B023
        f = []
        for j in range(m - 1):
            f += [[at(i, j), at(i, j + 1), at(i + 1, j + 1)] for i in range(n)]
            f += [[at(i, j), at(i + 1, j + 1), at(i + 1, j)] for i in range(n)]
            f += [[j, j + 1, at(0, j + 1)], [j, at(0, j + 1), at(0, j)]]
            f += [[j + 1, j, at(n, j)], [j + 1, at(n, j), at(n, j + 1)]]
        for i in range(n):
            f += [[0, at(i, 0), at(i + 1, 0)], [m - 1, at(i + 1, m - 1), at(i, m - 1)]]
        f = np.array(f)
        volume = np.einsum("ij,ij->i", v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]])).sum()
        f = f if volume > 0 else f[:, ::-1]
        world = frame.a + v @ np.stack([frame.along, frame.back, frame.up])
        body = _made(world, f)
        if body is None:
            raise SolidError("the hinge line lies outside of the wing")
        out.append(body)
    return out


def _rim(frame: Frame, flap) -> np.ndarray | None:
    """Outline of the face at the hinge: upper and lower side as (along, up)."""
    p = frame.local(triangles(flap))
    on = np.abs(p[..., 1]) < 1e-6
    q = p[on.all(1)].reshape(-1, 3)  # the cut face itself
    if len(q) < 3:
        return None
    q = np.unique(np.round(q[:, [0, 2]], 7), axis=0)
    out = []
    for sign in (1, -1):
        s = np.unique(q[:, 0])
        best = {x: sign * (sign * q[np.abs(q[:, 0] - x) < 2e-7, 1]).max() for x in s}
        rows = np.array([(x, r) for x, r in best.items()])
        # points inside of the face, or on its other side only, aren't on the outline
        keep, line = [], _hull_line(rows, sign)
        for (x, r), top in zip(rows, line, strict=True):
            if sign * r >= sign * top - 0.35 * abs(top):
                keep.append((x, r))
        out.append(np.array(keep))
    return out


def _hull_line(rows: np.ndarray, sign: int) -> np.ndarray:
    """The outline's height at the same places, from the median of its neighbours."""
    r = rows[:, 1]
    n = max(1, len(r) // 40)
    pad = np.pad(r, n, mode="edge")
    window = np.lib.stride_tricks.sliding_window_view(pad, 2 * n + 1)
    return sign * np.max(sign * window, axis=1)


def cut(tri: np.ndarray, surfaces: list, name: str = "the body") -> Cut:
    """``surfaces``: with ``id``, ``name``, ``hinge`` and ``gap`` [mm]."""
    out = Cut(solid(tri, name))
    whole = out.rest.volume()
    for s in surfaces:
        try:
            out.rest, frame, flap, rim = _take_out(out.rest, s, whole)
        except SolidError as e:
            raise SolidError(f"{s.name}: {e}") from None
        out.flaps[s.id] = (frame, flap, rim)
    return out


def _take_out(wing, s, whole: float):
    frame, gap = Frame.of(s.hinge), s.gap / 1000
    flat = abs(frame.along[1]) > 0.3
    # Another fin of the same body, or a winglet, stays. (On wings the ends are far from it.)
    reach = 0.5 * frame.length if not flat else max(0.5 * frame.length, 0.05)
    lo, hi = 0.0, frame.length
    for _ in range(3):
        region = lambda g, lo=lo, hi=hi: frame.box((lo - g, 0, -reach), (hi + g, FAR, reach))
        inside = wing ^ region(gap)
        mine, others = [], []
        for piece in inside.decompose():  # a tail behind the wing isn't part of the flap
            touches = frame.local(triangles(piece))[..., 1].min() < 1e-6
            (mine if touches else others).append(piece)
        if not mine:
            raise SolidError("there is nothing behind this hinge line")
        rest = wing - region(gap)
        for piece in others:
            rest = rest + piece
        # Beside a surface that reaches the tip, a crumb would hang in the air: it goes along.
        pieces = sorted(rest.decompose(), key=lambda p: -p.volume())
        crumbs = [p for p in pieces[1:] if p.volume() < CRUMB * whole]
        if not crumbs:
            break
        for p in crumbs:
            if frame.local(triangles(p))[..., 0].mean() > frame.length / 2:
                hi = FAR
            else:
                lo = -FAR
    flap = mine[0]
    for piece in mine[1:]:
        flap = flap + piece
    if gap:
        flap = flap ^ region(0.0)
    rim = _rim(frame, flap)
    if rim is None or min(map(len, rim)) < 2:
        raise SolidError("the hinge line lies outside of the wing")
    return rest, frame, flap, rim


def ends(tri: np.ndarray, hinge, gap: float) -> np.ndarray:
    """Those triangles of a deflected body that are side faces of a surface or of its recess.
    ``gap`` in mm."""
    f = Frame.of(hinge)
    p = f.local(tri)
    chord = p[..., 1].max(initial=0.0)
    out = np.zeros(len(tri), bool)
    for x in (0.0, f.length, -gap / 1000, f.length + gap / 1000):
        out |= (np.abs(p[..., 0] - x) < 2e-6).all(1)
    return tri[out & (np.abs(p[..., 2]).max(1) < max(chord, 0.5 * f.length))]
