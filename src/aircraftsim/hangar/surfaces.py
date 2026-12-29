"""From triangles to lifting surfaces: sections of wings, tails and fins, and hinge lines."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .spec import LIFTING

CHORD_GRID = 0.5 * (1 - np.cos(np.linspace(0, np.pi, 25)))  # fractions of the chord, from the front


@dataclass
class Flap:
    """The movable part of a lifting surface behind a hinge line."""

    id: str
    a: np.ndarray  # hinge line, ordered so that a positive deflection is as in ``hinge_axis``
    b: np.ndarray


@dataclass
class Lifting:
    """A lifting surface as a row of sections along its span.

    ``span``: 'y' for wings and tails (cut at constant y), 'z' for fins (cut at constant z)."""

    name: str
    span: str
    at: np.ndarray  # (n,) position of the sections along the span axis, increasing
    le: np.ndarray  # (n, 3) leading edge
    te: np.ndarray  # (n, 3) trailing edge
    camber: np.ndarray  # (n, len(CHORD_GRID)) mean line over the chord line, / chord
    thickness: np.ndarray  # (n, len(CHORD_GRID)) / chord
    flaps: list[Flap] = field(default_factory=list)

    @property
    def chord(self) -> np.ndarray:
        return np.linalg.norm(self.te - self.le, axis=1)

    def sample(self, at: np.ndarray):
        """Leading edge, trailing edge, camber and thickness at other positions."""
        f = lambda y: np.stack([np.interp(at, self.at, c) for c in y.T], axis=1)
        return f(self.le), f(self.te), f(self.camber), f(self.thickness)

    def planform(self) -> dict:
        """Projected area, span, mean aerodynamic chord and its quarter point."""
        k = 1 if self.span == "y" else 2
        s, x_le = self.at, self.le[:, 0]
        c = x_le - self.te[:, 0]
        area = np.trapezoid(c, s)
        w = c / area
        quarter = np.stack([x_le - c / 4, *self.le[:, 1:].T], axis=1)
        point = np.trapezoid(w[:, None] * quarter, s, axis=0)
        return {
            "area": area,
            "span": float(np.ptp(self.le[:, k])),
            "mac": np.trapezoid(c * c, s) / area,
            "quarter": point,
        }


def cut(tri: np.ndarray, axis: int, value: float) -> np.ndarray:
    """Segments (n, 2, 3) where a plane across ``axis`` cuts the triangles."""
    d = tri[:, :, axis] - value
    d = np.where(d == 0, 1e-12, d)
    hit = np.abs(np.sign(d).sum(1)) != 3
    tri, d = tri[hit], d[hit]
    if not len(tri):
        return np.zeros((0, 2, 3))
    # the corner that is alone on its side of the plane; its two edges are cut
    lone = np.argmax(np.sign(d) == -np.sign(np.sign(d).sum(1))[:, None], axis=1)
    i = np.arange(len(tri))
    out = []
    for k in (1, 2):
        j = (lone + k) % 3
        t = d[i, lone] / (d[i, lone] - d[i, j])
        out.append(tri[i, lone] + t[:, None] * (tri[i, j] - tri[i, lone]))
    return np.stack(out, axis=1)


def edge_lines(tri: np.ndarray, step: float, from_y: float = -np.inf) -> tuple:
    """Leading and trailing edges of everything thin that lies in the wind: wings, tails, fins,
    winglets and flaps, in separate bodies or in one piece, and as they are deflected. Two arrays
    (n, 2, 3) of short lines; the first one of each edge has no length.

    Every plane across the span cuts closed outlines out of the bodies, one for the wing and one
    for the tail. The front and the rear end of each outline are points of the edges. ``step`` is
    the distance of the planes, and only what is right of ``from_y`` counts."""
    if not len(tri):
        return np.zeros((0, 2, 3)), np.zeros((0, 2, 3))
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normal = np.abs(normal / np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-30))
    lead, trail = [], []
    for axis, side in ((1, 2), (2, 1)):  # wings are cut across y, fins across z
        p = tri[:, :, axis]
        lo, hi = max(p.min(), from_y if axis == 1 else -np.inf), p.max()
        # a little inside the tips, and not where the vertices of the symmetry plane are
        at = np.linspace(lo + 0.13 * step, hi - 0.07 * step, max(2, int((hi - lo) / step)))
        before = np.zeros((0, 2, 3))
        for v in at:
            hit = (p.min(1) < v) & (p.max(1) > v)
            found = _outlines(cut(tri[hit], axis, v), normal[hit], axis, side)
            ends = np.array([x[:2] for x in found]).reshape(-1, 2, 3)
            if axis == 2:
                ends = ends[ends[:, :, 1].mean(1) > from_y - step]  # with a fin in the middle
            for k, out in enumerate((lead, trail)):
                a, b = before[:, k], ends[:, k]
                out.append(np.stack([b, b], axis=1))
                if len(a) and len(b):  # each with its neighbour in the plane before
                    d = np.linalg.norm(a[:, None] - b[None], axis=2)
                    j = d.argmin(1)
                    i = np.flatnonzero(
                        (d.min(1) < 3 * step) & (d.argmin(0)[j] == np.arange(len(a)))
                    )
                    out[-1][j[i], 0] = a[i]
            before = ends
    return _followed(lead), _followed(trail)


def _followed(lines: list) -> np.ndarray:
    """Without single points that have no neighbour in the next plane either, such as on the flat
    end of a wing: that is no edge."""
    x = np.concatenate(lines) if lines else np.zeros((0, 2, 3))
    single = np.all(x[:, 0] == x[:, 1], axis=1)
    starts = {tuple(p) for p in x[~single, 0]}
    return x[[not s or tuple(p) in starts for s, p in zip(single, x[:, 1], strict=True)]]


def _outlines(seg: np.ndarray, normal: np.ndarray, axis: int, side: int) -> list[tuple]:
    """Each closed outline that looks like a wing's section: its front and rear end, and which of
    the segments belong to it. ``normal``: sizes of the components, for every segment."""
    if not len(seg):
        return []
    p = seg.reshape(-1, 3)
    tree = cKDTree(p)
    pairs = tree.query_pairs(2e-6, output_type="ndarray")
    own = np.arange(len(p)).reshape(-1, 2)
    i, j = np.concatenate([pairs, own]).T
    n, label = connected_components(coo_matrix((np.ones(len(i)), (i, j)), (len(p), len(p))), False)
    out = []
    for k in range(n):
        mine = label[::2] == k
        q, w = seg[mine], np.linalg.norm(seg[mine, 1] - seg[mine, 0], axis=1)
        if w.sum() <= 0:
            continue
        # Horizontal surfaces count in cuts across y, upright ones in cuts across z.
        if w @ normal[mine][:, side] < w @ normal[mine][:, axis]:
            continue
        flat = q.reshape(-1, 3)[:, [0, side]]
        mid = np.average(q.mean(1)[:, [0, side]], axis=0, weights=w)
        d = q.mean(1)[:, [0, side]] - mid
        long = np.linalg.eigh((w[:, None] * d).T @ d)[1][:, 1]  # along the section
        length = np.ptp(flat @ long)
        if abs(long[0]) < 0.5 or np.ptp(flat @ np.array([-long[1], long[0]])) > 0.35 * length:
            continue
        r = q.reshape(-1, 3)
        x0, x1 = r[:, 0].max(), r[:, 0].min()
        le, te = (r[near].mean(0) for near in (r[:, 0] > x0 - 0.002 * length,
                                               r[:, 0] < x1 + 0.002 * length))  # fmt: skip
        le[0], te[0] = x0, x1
        out.append((le, te, mine))
    return out


@dataclass
class Rows:
    """One lifting surface as the stall sees it: sections that follow each other along the span."""

    upright: bool  # a fin, or the steeper kind of V-tail
    chord: float  # mean [m]
    area: float  # [m²]
    width: float  # along the span [m]
    seg: np.ndarray  # (n, 2, 3) pieces of the outlines
    at: np.ndarray  # (n,) where on the chord they are, 0 in front, 1 at the rear
    up: np.ndarray  # (n,) upwards part of the outward normal
    main: bool = False

    @classmethod
    def of(cls, upright: bool, gap: float, sections: list[_Section]) -> Rows:
        """``gap``: distance of the sections."""
        chord = np.array([s.le[0] - s.te[0] for s in sections])
        at = [(s.le[0] - s.seg[:, :, 0].mean(1)) / c for s, c in zip(sections, chord, strict=True)]
        up = -np.concatenate([s.normal[:, 2] for s in sections])
        return cls(upright, float(np.average(chord, weights=chord)), float(chord.sum() * gap),
                   gap * len({s.k for s in sections}), np.concatenate([s.seg for s in sections]),
                   np.concatenate(at), up)  # fmt: skip


def lifting_rows(tri: np.ndarray, step: float) -> list[Rows]:
    """Wings, tails, fins and winglets, in separate bodies or in one piece, found by their
    sections as in ``edge_lines``. The largest surface that lies flat is the main wing, with its
    other half if the fuselage is in between. ``tri`` has its normals outwards."""
    if not len(tri):
        return []
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normal = normal / np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-30)
    out, chord = [], 0.0  # chord: that of the main wing, once it is known
    for axis, side in ((1, 2), (2, 1)):  # first what lies flat
        p = tri[:, :, axis]
        lo, hi = p.min(), p.max()
        n = max(2, int((hi - lo) / step))
        gap, sections = (hi - lo) / n, []
        for k, v in enumerate(lo + (np.arange(n) + 0.47) * gap):
            hit = (p.min(1) < v) & (p.max(1) > v)
            seg, nn = cut(tri[hit], axis, v), normal[hit]
            for le, te, mine in _outlines(seg, np.abs(nn), axis, side):
                sections.append(_Section(k, le, te, seg[mine], nn[mine]))
        # Slices of a long fuselage look like sections, too, but make a narrow surface. They go
        # first, for the tail often ends where the fuselage ends.
        parts = _joined(sections, 4 * gap, te=False)
        rows = [Rows.of(axis == 2, gap, x) for x in parts]
        if axis == 1 and rows:
            chord = max(rows, key=lambda r: r.area * r.width).chord
        slim = [r.width < 0.3 * r.chord and r.chord > 1.3 * chord for r in rows]
        sections = [s for x, bad in zip(parts, slim, strict=True) if not bad for s in x]
        # Behind a hinge line, or beside a control surface, only one of the two edges goes on.
        for x in _joined(sections, 4 * gap):
            if len({s.k for s in x}) >= 3:  # otherwise the corner of something
                out.append(Rows.of(axis == 2, gap, x))
    flat = [r for r in out if not r.upright]
    if flat:
        most = max(flat, key=lambda r: r.area * r.width).area
        for r in flat:
            r.main = bool(r.area > 0.5 * most and r.width > 0.3 * r.chord)
    return out


@dataclass
class _Section:
    k: int  # number of the plane
    le: np.ndarray
    te: np.ndarray
    seg: np.ndarray
    normal: np.ndarray


def _joined(sections: list[_Section], near: float, te: bool = True) -> list[list[_Section]]:
    """Sections that belong to one surface: neighbours with the same leading edge, or also with
    the same trailing edge."""
    if not sections:
        return []
    k = np.array([s.k for s in sections])
    ends = [np.array([s.le for s in sections])] + te * [np.array([s.te for s in sections])]
    same = [np.linalg.norm(x[:, None] - x[None], axis=2) < near for x in ends]
    link = (np.abs(k[:, None] - k[None]) <= 2) & np.any(same, axis=0)
    label = connected_components(coo_matrix(link), False)[1]
    return [[sections[i] for i in np.flatnonzero(label == g)] for g in np.unique(label)]


def section(seg: np.ndarray, side: int):
    """Leading edge, trailing edge, camber and thickness of one cut. ``side``: the coordinate
    across the surface (2 for wings, 1 for fins); camber counts towards negative ``side``."""
    if not len(seg):  # between two halves of a wing
        return None
    p = seg.reshape(-1, 3)
    x0, x1 = p[:, 0].max(), p[:, 0].min()
    chord = x0 - x1
    if chord <= 1e-6:
        return None
    le = p[p[:, 0] > x0 - 0.002 * chord].mean(0)
    te = p[p[:, 0] < x1 + 0.004 * chord].mean(0)
    le[0], te[0] = x0, x1
    x = x0 - CHORD_GRID * chord
    lo, hi = np.full(len(x), np.nan), np.full(len(x), np.nan)
    a, b = seg[:, 0], seg[:, 1]
    for k, xk in enumerate(x[1:-1], 1):
        on = (np.minimum(a[:, 0], b[:, 0]) <= xk) & (np.maximum(a[:, 0], b[:, 0]) > xk)
        if on.any():
            t = (xk - a[on, 0]) / (b[on, 0] - a[on, 0])
            s = a[on, side] + t * (b[on, side] - a[on, side])
            lo[k], hi[k] = s.min(), s.max()
    line = le[side] + CHORD_GRID * (te[side] - le[side])
    mid, thick = -((lo + hi) / 2 - line) / chord, (hi - lo) / chord
    ok = np.isfinite(mid)
    ok[[0, -1]] = True
    mid[[0, -1]], thick[[0, -1]] = 0.0, 0.0
    fill = lambda v: np.interp(CHORD_GRID, CHORD_GRID[ok], v[ok])  # gap in front of a flap
    return le, te, fill(mid), fill(thick)


def lifting(name: str, tri: np.ndarray, span: str = "y", n: int = 72, ends=None) -> Lifting:
    """Cut a surface (all its bodies together, flaps included) into sections, over its whole
    span or between ``ends``."""
    axis = 1 if span == "y" else 2
    side = 2 if span == "y" else 1
    p = tri.reshape(-1, 3)[:, axis]
    lo, hi = ends if ends is not None else (p.min(), p.max())
    # A little inside the tips, and never exactly on the symmetry plane, where vertices sit.
    e = 0.004 * (hi - lo)
    at = np.linspace(lo + e, hi - e, n)
    rows = [(y, section(cut(tri, axis, y), side)) for y in at]
    rows = [(y, s) for y, s in rows if s is not None]
    if len(rows) < 6:
        raise ValueError(f"{name}: no usable sections, is this a lifting surface?")
    at = np.array([y for y, _ in rows])
    le, te, camber, thick = (np.array([s[k] for _, s in rows]) for k in range(4))
    # Slits beside a control surface leave single sections without it: a median removes them.
    med = lambda v: np.median(np.stack([v[_shift(len(v), k)] for k in (-2, -1, 0, 1, 2)]), axis=0)
    le_m, te_m = med(le), med(te)
    chord = np.abs(le_m[:, 0] - te_m[:, 0])
    odd = np.abs((le[:, 0] - te[:, 0]) - chord) > 0.08 * chord
    keep = ~odd
    if keep.sum() >= 6:
        at, le, te, camber, thick = (v[keep] for v in (at, le, te, camber, thick))
    # Extend to the true tips.
    at = at.copy()
    at[0], at[-1] = lo, hi
    le[[0, -1], axis] = te[[0, -1], axis] = lo, hi
    return Lifting(name, span, at, le, te, camber, thick)


def split_tips(wing: Lifting, tri: np.ndarray) -> tuple[Lifting, list[Lifting]]:
    """Wing tips that turn up (or down) steeply are winglets: cuts across the span would take
    them for enormously thick sections. They are cut off the wing and sliced across z instead."""
    half = np.abs(wing.at).max()
    tips = []
    for side in (-1, 1):
        ys, ratio, height = np.linspace(0.5, 0.999, 120) * half * side, [], []
        for y in ys:
            q = cut(tri, 1, y).reshape(-1, 3)
            height.append(np.ptp(q[:, 2]) if len(q) else 0.0)
            ratio.append(height[-1] / max(np.ptp(q[:, 0]), 1e-6) if len(q) else 0.0)
        usual = np.median(ratio[:72])  # 0.5 to 0.8 of the half span
        steep = np.flatnonzero(
            (np.array(ratio) > max(2.5 * usual, 0.25)) & (np.abs(ys) > 0.85 * half)
        )
        if not len(steep):
            continue
        inner = abs(ys[max(steep[0] - 1, 0)])
        outer = tri[(tri.mean(1)[:, 1] * side) > inner]
        inside = (wing.at * side > 0) & (np.abs(wing.at) < inner)
        k = np.flatnonzero(inside)[-1 if side > 0 else 0]
        z = (wing.le[k, 2] + wing.te[k, 2]) / 2
        p = outer.reshape(-1, 3)[:, 2]
        end = p.min() if z - p.min() > p.max() - z else p.max()
        skin = 0.6 * wing.thickness[k].max() * wing.chord[k] * np.sign(end - z)
        if abs(end - z) < 3 * abs(skin):
            continue
        try:
            fin = lifting(
                f"{wing.name} tip {'right' if side > 0 else 'left'}", outer, "z", 30,
                sorted((z + skin, end)),
            )  # fmt: skip
        except ValueError:
            continue
        i = 0 if end > z else -1  # its root moves on to the wing
        fin.at[i] = fin.le[i, 2] = fin.te[i, 2] = z
        tips.append((side, inner, float(fin.le[i, 1]), fin))
    for side, inner, y, _ in tips:
        keep = wing.at * side < inner
        arrays = [v[keep] for v in (wing.at, wing.le, wing.te, wing.camber, wing.thickness)]
        i, j = (-1, -2) if side > 0 else (0, 1)
        at, le, te = (v.copy() for v in arrays[:3])
        t = (y - at[i]) / (at[i] - at[j])
        at[i], le[i], te[i] = y, le[i] + t * (le[i] - le[j]), te[i] + t * (te[i] - te[j])
        wing = Lifting(wing.name, "y", at, le, te, *arrays[3:], wing.flaps)
    return wing, [fin for *_, fin in tips]


def _shift(n: int, k: int) -> np.ndarray:
    return np.clip(np.arange(n) + k, 0, n - 1)


# --------------------------------------------------------------------------- hinge lines
def turning(rpy) -> np.ndarray:
    """Rotation matrix of roll, pitch and yaw [deg]: its columns are the turned axes."""
    (sr, sp, sy), (cr, cp, cy) = np.sin(np.radians(rpy)), np.cos(np.radians(rpy))
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])  # fmt: skip


def hinge_axis(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Unit vector along the hinge. A positive deflection turns right-handed about it: trailing
    edge down on wings and tails (axis to the right), to the right on fins (axis upwards)."""
    d = np.asarray(b, float) - np.asarray(a, float)
    d = d / np.linalg.norm(d)
    if abs(d[1]) > 0.3:
        return d if d[1] > 0 else -d
    return d if d[2] < 0 else -d


def host(spec, mesh, s) -> int | None:
    """The wing, tail or fin a control surface belongs to: the one chosen, else the closest."""
    if s.wing is not None:
        return s.wing
    points = np.array(s.hinge)
    best, dist = None, np.inf
    for i, b in enumerate(spec.bodies):
        if b.role in LIFTING:
            v = mesh.body(i)[0]
            v = v[:: max(1, len(v) // 4000)]
            d = np.linalg.norm(v[:, None] - points[None], axis=2).min(0).mean()
            if d < dist:
                best, dist = i, d
    return best


def rotate(p: np.ndarray, hinge, rad) -> np.ndarray:
    """Points turned about a hinge line by one angle, or by one each; positive as in
    ``hinge_axis``."""
    a, b = np.array(hinge, float)
    u, r, rad = hinge_axis(a, b), p - a, np.asarray(rad)[..., None]
    along = np.sum(r * u, axis=-1, keepdims=True) * u
    return a + r * np.cos(rad) + np.cross(u, r) * np.sin(rad) + along * (1 - np.cos(rad))


def suggest_hinge(tri: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Line along the front edge of a control surface body, halfway up its thickness."""
    p = tri.reshape(-1, 3)
    axis = 1 if np.ptp(p[:, 1]) >= np.ptp(p[:, 2]) else 2
    side = 3 - axis
    lo, hi = p[:, axis].min(), p[:, axis].max()
    pts = []
    for y in np.linspace(lo + 0.06 * (hi - lo), hi - 0.06 * (hi - lo), 15):
        q = cut(tri, axis, y).reshape(-1, 3)
        if len(q):
            front = q[q[:, 0] > q[:, 0].max() - 0.12 * np.ptp(q[:, 0]) - 1e-9]
            pts.append((y, q[:, 0].max(), (front[:, side].min() + front[:, side].max()) / 2))
    if len(pts) < 2:
        raise ValueError("this body has no front edge along its span")
    y, x, s = np.array(pts).T
    fx, fs = np.polyfit(y, x, 1), np.polyfit(y, s, 1)
    ends = []
    for v in (lo, hi):
        q = np.zeros(3)
        q[0], q[axis], q[side] = np.polyval(fx, v), v, np.polyval(fs, v)
        ends.append(q)
    return ends[0], ends[1]


def pin_axis(verts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """End points of the axis of a long thin body (a hinge pin)."""
    c = (verts.max(0) + verts.min(0)) / 2
    _, _, vt = np.linalg.svd(verts - verts.mean(0), full_matrices=False)
    t = (verts - c) @ vt[0]
    r = verts - np.outer(t, vt[0])
    c = (r.max(0) + r.min(0)) / 2  # centre of the round cross-section
    return c + t.min() * vt[0], c + t.max() * vt[0]


def silhouettes(tri: np.ndarray, n: int = 300) -> tuple[np.ndarray, np.ndarray]:
    """Projected areas seen along x, y, z and the centroids of these projections: the triangles
    are sprinkled with points, and the cells of a picture (about n x n) that got one are counted."""
    rng = np.random.default_rng(0)
    e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    normal = np.abs(np.cross(e1, e2))
    p = tri.reshape(-1, 3)
    lo, size = p.min(0), np.ptp(p, axis=0)
    area, center = np.zeros(3), np.tile(lo + size / 2, (3, 1))
    for axis in range(3):
        keep = [i for i in range(3) if i != axis]
        w = normal[:, axis]
        if w.sum() <= 0:
            continue
        k = rng.choice(len(tri), 8 * n * n, p=w / w.sum())
        u, v = rng.random((2, len(k)))
        flip = u + v > 1
        u, v = np.where(flip, 1 - u, u)[:, None], np.where(flip, 1 - v, v)[:, None]
        q = (tri[k, 0] + u * e1[k] + v * e2[k])[:, keep] - lo[keep]
        h = np.sqrt(size[keep].prod()) / n
        ij = np.floor(q / h).astype(int) + 1
        hit = np.zeros(ij.max(0) + 2, bool)
        hit[ij[:, 0], ij[:, 1]] = True
        inner = hit[:-2, 1:-1] & hit[2:, 1:-1] & hit[1:-1, :-2] & hit[1:-1, 2:]
        # a cell on the rim is half covered on average
        cover = np.where(inner, 1.0, 0.5) * hit[1:-1, 1:-1]
        area[axis] = cover.sum() * h * h
        for m, i in enumerate(keep):
            at = lo[i] + (np.arange(cover.shape[m]) + 0.5) * h
            center[axis, i] = cover.sum(1 - m) @ at / cover.sum()
    return area, center
