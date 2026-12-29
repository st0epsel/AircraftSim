"""Vortex lattice for several lifting surfaces with flaps (docs/concepts/aircraft-editor.md, 5).

Horseshoe vortices with their trailing legs along the body's x axis, as in AVL: the influence
matrix then depends on the shape only, and one factorisation serves every angle of attack,
sideslip, rotation rate and deflection. Each strip can be given an extra angle ("decambering")
with which ``estimate.py`` brings in the real section's lift, friction and stall.

Editor axes (x forward, y right, z down); everything is for unit speed and unit density."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import lu_factor, lu_solve

from .surfaces import CHORD_GRID, Flap, Lifting, hinge_axis

AFT = np.array([-1.0, 0.0, 0.0])


def _horseshoes(p, a, b, core):
    """Velocity (points, vortices, 3) at ``p`` for unit circulation inf -> a -> b -> inf."""
    ra, rb = p[:, None] - a[None], p[:, None] - b[None]
    na, nb = np.linalg.norm(ra, axis=2), np.linalg.norm(rb, axis=2)
    c2 = core[None] ** 2
    dot = np.sum(ra * rb, axis=2)
    bound = np.cross(ra, rb) * ((1 / na + 1 / nb) / (na * nb + dot + c2))[..., None]
    leg = lambda r, n: np.cross(r, AFT) / (n * (n - r @ AFT) + c2)[..., None]
    return (bound + leg(ra, na) - leg(rb, nb)) / (4 * np.pi)


@dataclass
class Strip:
    """Data per strip, stacked over all surfaces."""

    surface: np.ndarray  # index of the lifting surface
    at: np.ndarray  # position along its span
    chord: np.ndarray
    width: np.ndarray  # along the surface (not projected)
    quarter: np.ndarray  # (n, 3) quarter-chord point
    span_dir: np.ndarray  # (n, 3)
    normal: np.ndarray  # (n, 3)
    alpha0: np.ndarray  # zero-lift angle of the thin section
    sweep: np.ndarray  # cosine of the quarter-chord sweep
    cm0: np.ndarray  # moment coefficient of the thin section about the quarter chord


class Lattice:
    def __init__(self, surfaces: list[Lifting], n_span: int = 30, n_chord: int = 8):
        self.surfaces = surfaces
        self.nc = n_chord
        flaps = [f for s in surfaces for f in s.flaps]
        self.flap_ids = [f.id for f in flaps]
        big = max(np.ptp(s.at) for s in surfaces)
        a, b, ctrl, normal, d_normal, strips, core = [], [], [], [], [], [], []
        for k, s in enumerate(surfaces):
            n = max(8, int(round(n_span * (np.ptp(s.at) / big) ** 0.5)))
            edge = _borders(s, n)
            le, te, _, _ = s.sample(edge)
            mid = 0.5 * (edge[1:] + edge[:-1])
            m_le, m_te, camber, _ = s.sample(mid)
            m_le, m_te = 0.5 * (le[1:] + le[:-1]), 0.5 * (te[1:] + te[:-1])
            chord = np.linalg.norm(m_te - m_le, axis=1)
            tc = (m_te - m_le) / chord[:, None]
            ts = 0.5 * ((le[1:] - le[:-1]) + (te[1:] - te[:-1]))
            if s.span == "z":
                ts = -ts  # upwards
            ts = ts - np.sum(ts * tc, axis=1, keepdims=True) * tc
            width = np.linalg.norm(ts, axis=1)
            ts = ts / width[:, None]
            nrm = np.cross(tc, ts)
            x = (np.arange(n_chord) + 0.25) / n_chord
            xc = (np.arange(n_chord) + 0.75) / n_chord
            slope = np.array([np.gradient(c, CHORD_GRID, edge_order=2) for c in camber])
            at_c = np.array([np.interp(xc, CHORD_GRID, g) for g in slope])
            v0, v1 = (le[:-1], te[:-1]), (le[1:], te[1:])
            if s.span == "z":
                v0, v1 = v1, v0
            for j in range(n_chord):
                a.append(v0[0] + x[j] * (v0[1] - v0[0]))
                b.append(v1[0] + x[j] * (v1[1] - v1[0]))
                ctrl.append(m_le + xc[j] * (m_te - m_le))
                nv = nrm - at_c[:, j : j + 1] * tc
                nv /= np.linalg.norm(nv, axis=1, keepdims=True)
                normal.append(nv)
                core.append(0.02 * width + 1e-4)
                front = m_le + j / n_chord * (m_te - m_le)
                back = m_le + (j + 1) / n_chord * (m_te - m_le)
                dn = np.zeros((len(mid), len(flaps), 3))
                for i, f in enumerate(flaps):
                    if any(f is g for g in s.flaps):
                        part = _behind(f, s, mid, front, back)
                        dn[:, i] = part[:, None] * np.cross(hinge_axis(f.a, f.b), nv)
                d_normal.append(dn)
            th = np.linspace(0, np.pi, 181)
            g = np.array([np.interp(0.5 * (1 - np.cos(th)), CHORD_GRID, y) for y in slope])
            int_ = lambda w, g=g, th=th: np.trapezoid(g * w, th, axis=1)
            a0 = int_(1 - np.cos(th)) / np.pi
            a1, a2 = 2 / np.pi * int_(np.cos(th)), 2 / np.pi * int_(np.cos(2 * th))
            q = le + 0.25 * (te - le)
            dq = q[1:] - q[:-1]
            sweep = np.linalg.norm(dq[:, 1:], axis=1) / np.linalg.norm(dq, axis=1)
            strips.append(
                (np.full(len(mid), k), mid, chord, width, m_le + 0.25 * (m_te - m_le), ts, nrm,
                 a0, sweep, np.pi / 4 * (a2 - a1))
            )  # fmt: skip
            # panels are stored chordwise outermost here; reorder to strip-major below
        cat = lambda rows: _strip_major(rows, n_chord)
        self.a, self.b, self.ctrl = cat(a), cat(b), cat(ctrl)
        self.normal, self.d_normal = cat(normal), cat(d_normal)
        core = cat(core)
        self.strip = Strip(*(np.concatenate(c) for c in zip(*strips, strict=True)))
        self.ns = len(self.strip.chord)
        w = _horseshoes(self.ctrl, self.a, self.b, core)
        self.lu = lu_factor(np.einsum("ijk,ik->ij", w, self.normal))
        self.mid = 0.5 * (self.a + self.b)
        self.w_mid = _horseshoes(self.mid, self.a, self.b, core)
        self.leg = self.b - self.a
        self.trefftz = self._trefftz()
        ones = np.repeat(np.eye(self.ns), n_chord, axis=0)  # (panels, strips)
        self.g_decamber = lu_solve(self.lu, -ones)

    def _trefftz(self) -> np.ndarray:
        """Matrix T so that the induced drag is g_s @ T @ g_s for the strips' circulations: the
        flow across the wake far behind the aircraft. The forces on the panels also contain the
        induced drag, but as a small difference of large numbers."""
        s = self.strip
        a, b = self.a[:: self.nc, 1:], self.b[:: self.nc, 1:]  # (strips, 2): y, z of the legs
        mid = 0.5 * (a + b)

        def flow(q, sign):  # a straight vortex along x: velocity (0, -rz, ry) / (2 pi r^2)
            r = mid[:, None] - q[None]
            return sign * np.stack([-r[..., 1], r[..., 0]], -1) / np.sum(r * r, -1)[..., None]

        w = (flow(a, 1.0) + flow(b, -1.0)) / (2 * np.pi)
        return -0.5 * np.einsum("ijk,ik->ij", w, s.normal[:, 1:]) * s.width[:, None]

    def induced_drag(self, g: np.ndarray) -> np.ndarray:
        gs = g.reshape(len(g), self.ns, self.nc).sum(2)
        return np.einsum("ci,ij,cj->c", gs, self.trefftz, gs)

    def circulation(self, v: np.ndarray, omega=None, flaps=None, ref=None, decamber=None):
        """Circulation (cases, panels) for the motion ``v`` (cases, 3) of the aircraft through the
        air, rotation ``omega`` about ``ref`` and deflections ``flaps`` (cases, n_flaps) [rad]."""
        air = self._air(self.ctrl, v, omega, ref)
        n = self.normal[None]
        if flaps is not None:
            n = n + np.einsum("cf,pfk->cpk", flaps, self.d_normal)
        g = lu_solve(self.lu, -np.sum(air * n, axis=2).T).T
        if decamber is not None:
            g = g + decamber @ self.g_decamber.T
        return g

    @staticmethod
    def _air(points, v, omega, ref):
        air = np.broadcast_to(-v[:, None], (len(v), len(points), 3))
        if omega is not None:
            air = air - np.cross(omega[:, None], points[None] - ref)
        return air

    def lift_coefficient(self, g: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Section lift coefficients (cases, strips)."""
        return (
            2
            * g.reshape(len(g), self.ns, self.nc).sum(2)
            / (self.strip.chord * self.section_speed(v))
        )

    def section_speed(self, v: np.ndarray) -> np.ndarray:
        """Speed across the span (cases, strips); sideways flow along the span does nothing."""
        along = v @ self.strip.span_dir.T
        return np.sqrt(np.maximum(np.sum(v * v, 1)[:, None] - along**2, 1e-6))

    def forces(self, g: np.ndarray, v: np.ndarray, omega=None, ref=None) -> np.ndarray:
        """Force on every panel (cases, panels, 3) by Kutta-Joukowski."""
        air = self._air(self.mid, v, omega, ref) + np.einsum("cj,ijk->cik", g, self.w_mid)
        return g[..., None] * np.cross(air, self.leg[None])


def _strip_major(rows: list[np.ndarray], nc: int) -> np.ndarray:
    """[surface][chordwise j] arrays over strips -> one array, chordwise index fastest."""
    out = []
    for k in range(0, len(rows), nc):
        block = np.stack(rows[k : k + nc], axis=1)  # (strips, nc, ...)
        out.append(block.reshape(len(block) * nc, *block.shape[2:]))
    return np.concatenate(out)


def _borders(s: Lifting, n: int) -> np.ndarray:
    """Strip borders: finer towards free tips, with a border at each end of every flap."""
    lo, hi = s.at[0], s.at[-1]
    t = np.linspace(0, np.pi, n + 1)
    even, fine = np.linspace(0, 1, n + 1), 0.5 * (1 - np.cos(t))
    edge = lo + (hi - lo) * (0.35 * even + 0.65 * fine)
    axis = 1 if s.span == "y" else 2
    ends = sorted({round(float(np.clip(q[axis], lo, hi)), 6) for f in s.flaps for q in (f.a, f.b)})
    for y in ends:
        inner = edge[1:-1]
        i = 1 + int(np.argmin(np.abs(inner - y)))
        if min(y - lo, hi - y) > 0.3 * (hi - lo) / n and y not in edge:
            edge[i] = y
    return np.unique(edge)


def _behind(f: Flap, s: Lifting, mid, front, back) -> np.ndarray:
    """Share of each panel that lies behind the hinge line of ``f`` (0 beside the flap)."""
    axis = 1 if s.span == "y" else 2
    y0, y1 = sorted((f.a[axis], f.b[axis]))
    a, b = (f.a, f.b) if f.a[axis] <= f.b[axis] else (f.b, f.a)
    x = np.interp(mid, [a[axis], b[axis]], [a[0], b[0]])
    part = np.clip((x - back[:, 0]) / (front[:, 0] - back[:, 0]), 0, 1)
    return np.where((mid > y0) & (mid < y1), part, 0.0)
