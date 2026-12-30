"""Aerodynamics without CFD: vortex lattice + section data (docs/concepts/aircraft-editor.md, 5).

    python -m aircraftsim.hangar.estimate <name>       writes hangar/<name>/aero_estimate.json

The lattice gives every strip's lift without friction. NeuralFoil gives the real section's lift
at the strip's local angle. Each strip gets the extra angle ("decambering") at which both agree.
So friction, flap losses and the stall act on the whole lift distribution."""

from __future__ import annotations

import json
import sys

import numpy as np

from . import airflow
from . import spec as store
from .jobs import polite
from .spec import Spec
from .stl import Mesh
from .surfaces import (
    CHORD_GRID,
    Flap,
    Lifting,
    hinge_axis,
    host,
    lifting,
    silhouettes,
    split_tips,
)
from .vlm import Lattice

RAD = np.pi / 180
RHO, NU, G0 = 1.225, 1.46e-5, 9.80665
ALPHA = np.arange(-14.0, 26.1, 2.0)
BETA = np.array([0.0, 5.0, 10.0, 15.0, 22.0])
DELTA = np.array([-30.0, -20.0, -10.0, 0.0, 10.0, 20.0, 30.0])
POLAR_ALPHA = np.arange(-30.0, 30.1, 1.0)
POLAR_STATIONS = 7


class EstimateError(ValueError):
    """The aircraft isn't ready for an estimate; the message says what is missing."""


# ------------------------------------------------------------------------------ geometry
def lifting_surfaces(spec: Spec, mesh: Mesh) -> list[Lifting]:
    """Wing, tail and fins with their control surfaces. All wing bodies together form the wing,
    all tail bodies the tail; every fin stands alone."""
    groups: dict[str, list[int]] = {}
    here = set(airflow.bodies(spec))
    for i, b in enumerate(spec.bodies):
        if b.role in store.LIFTING and i in here:
            groups.setdefault(b.role if b.role != "fin" else f"fin {i}", []).append(i)
    if "wing" not in groups:
        raise EstimateError("no body in the airflow is marked as a wing")
    flaps: dict[str, list[Flap]] = {}
    for s in spec.surfaces:
        w = host(spec, mesh, s)
        key = next((k for k, ids in groups.items() if w in ids), None)
        if key is None:
            raise EstimateError(
                f"{s.name}: choose the wing, tail or fin it belongs to (in the airflow)"
            )
        if s.body is not None:
            groups[key].append(s.body)
        flaps.setdefault(key, []).append(Flap(s.id, np.array(s.hinge[0]), np.array(s.hinge[1])))
    out = []
    for key, ids in sorted(groups.items(), key=lambda kv: kv[0] != "wing"):
        tri = np.concatenate([mesh.triangles(i) for i in ids])
        try:
            s = lifting(key, tri, "z" if key.startswith("fin") else "y")
        except ValueError as e:
            raise EstimateError(str(e)) from None
        s.flaps = flaps.get(key, [])
        tips: list[Lifting] = []
        if s.span == "y":
            s, tips = split_tips(s, tri)
        out += [s, *tips]
    for fin in out:
        if fin.span == "z":
            _close_gap(out[0], fin)
    return out


def _close_gap(wing: Lifting, fin: Lifting):
    """Let a winglet and the wing tip share an edge. Air would leak through a gap that the bodies
    only have because one is glued to the other."""
    y = float(fin.le[:, 1].mean())
    i = -1 if y > 0 else 0
    tip = (wing.le[i] + wing.te[i]) / 2
    k = min((0, -1), key=lambda k: abs(fin.at[k] - tip[2]))
    root = (fin.le[k] + fin.te[k]) / 2
    if np.abs(root - tip).max() > 0.3 * wing.chord[i]:
        return
    fin.at[k] = fin.le[k, 2] = fin.te[k, 2] = tip[2]
    wing.at[i] = wing.le[i, 1] = wing.te[i, 1] = root[1]


def notes(surfaces: list[Lifting]) -> list[str]:
    """What the shape says against trusting the estimate."""
    out = []
    for s in surfaces:
        if s.span == "y" and s.chord.max() > 2.5 * np.median(s.chord):
            out.append(
                f"The body marked as {s.name} seems to contain more, like the fuselage or the "
                "tail. Separate bodies give a better estimate, or use the wind tunnel."
            )
    return out


def symmetric(surfaces: list[Lifting], spec: Spec, mesh: Mesh) -> bool:
    """Left and right are alike (within what a CAD export makes of a mirrored part)."""
    if not airflow.even(spec, mesh):
        return False
    for s in surfaces:
        if s.span == "y":
            y = np.linspace(0.02, 0.97, 25) * np.abs(s.at).max()
            (l0, t0, _, _), (l1, t1, _, _) = s.sample(-y), s.sample(y)
            flip = np.array([1, -1, 1])
            err = max(np.abs(l0 * flip - l1)[:, 0].max(), np.abs(t0 * flip - t1)[:, 0].max())
            if err > 0.06 * s.chord.max() or abs(s.at[0] + s.at[-1]) > 0.02 * np.ptp(s.at):
                return False
    fins = sorted(float(s.le[:, 1].mean()) for s in surfaces if s.span == "z")
    return all(abs(a + b) < 0.02 for a, b in zip(fins, reversed(fins), strict=True))


def even_out(surfaces: list[Lifting]) -> list[Lifting]:
    """Make an almost symmetric aircraft exactly symmetric: wings get the mean of both sides, a
    left fin becomes the mirror image of the right one. Otherwise the noise of the two meshes
    acts like a small sideslip."""
    flip = np.array([1.0, -1.0, 1.0])
    out = []
    for s in surfaces:
        y = float(s.le[:, 1].mean())
        if s.span == "y":
            at = np.unique(np.abs(s.at).round(5))
            at = np.r_[-at[::-1], at] if at[0] > 0 else np.r_[-at[:0:-1], at]
            (l0, t0, c0, h0), (l1, t1, c1, h1) = s.sample(at), s.sample(-at)
            mean = lambda a, b: 0.5 * (a + b)
            out.append(
                Lifting(s.name, "y", at, mean(l0, l1 * flip), mean(t0, t1 * flip), mean(c0, c1),
                        mean(h0, h1), s.flaps)
            )  # fmt: skip
        elif abs(y) < 0.005:
            side = np.array([1.0, 0.0, 1.0])
            out.append(
                Lifting(s.name, "z", s.at, s.le * side, s.te * side, 0 * s.camber, s.thickness,
                        s.flaps)
            )  # fmt: skip
        elif y < 0:
            r = min(
                (x for x in surfaces if x.span == "z"), key=lambda x: abs(x.le[:, 1].mean() + y)
            )
            out.append(
                Lifting(s.name, "z", r.at, r.le * flip, r.te * flip, -r.camber, r.thickness,
                        s.flaps)
            )  # fmt: skip
        else:
            out.append(s)
    return out


# -------------------------------------------------------------------------- section data
def _airfoil(camber, thickness):
    import aerosandbox as asb

    t = np.clip(thickness, 0.004, None)
    t = t * min(1.0, 0.20 / t.max())  # a pod in the section is not an airfoil: cap at 20 %
    c = camber * min(1.0, 0.08 / max(np.abs(camber).max(), 1e-9))
    t = t * np.where(CHORD_GRID < 1e-9, 0.0, 1.0)
    up, lo = c + t / 2, c - t / 2
    xy = np.stack([np.r_[CHORD_GRID[::-1], CHORD_GRID[1:]], np.r_[up[::-1], lo[1:]]], axis=1)
    return asb.Airfoil("section", coordinates=xy)


TURBULENT = {"xtr_upper": 0.0, "xtr_lower": 0.0}  # from the leading edge, as in the wind tunnel


def _polar(airfoil, re, hinge=None, deflection=0.0, **kw) -> np.ndarray:
    """(3, angles) lift, drag, moment coefficients over ``POLAR_ALPHA``."""
    if deflection and hinge is not None:
        airfoil = airfoil.add_control_surface(deflection=deflection, hinge_point_x=hinge)
    a = airfoil.get_aero_from_neuralfoil(alpha=POLAR_ALPHA, Re=re, model_size="large", **kw)
    one = lambda k: np.broadcast_to(np.asarray(a[k], float), POLAR_ALPHA.shape)
    return np.stack([one("CL"), one("CD"), one("CM")])


class Sections:
    """Polars for every strip of a lattice, with any flap deflected."""

    def __init__(self, lat: Lattice, speed: float):
        self.lat = lat
        s = lat.strip
        self.index, self.weight, self.stations = [], [], []
        polars = np.zeros((lat.ns, 3, len(POLAR_ALPHA)))
        self.turbulent = np.zeros_like(polars)  # with a turbulent boundary layer everywhere
        for k, surf in enumerate(lat.surfaces):
            on = np.flatnonzero(s.surface == k)
            lo, hi = surf.at[0], surf.at[-1]
            at = lo + (hi - lo) * np.linspace(0.03, 0.97, POLAR_STATIONS)
            le, te, camber, thick = surf.sample(at)
            chord = np.linalg.norm(te - le, axis=1)
            foils = [_airfoil(c, t) for c, t in zip(camber, thick, strict=True)]
            table = np.stack([_polar(f, speed * c / NU) for f, c in zip(foils, chord, strict=True)])
            rough = np.stack([_polar(f, speed * c / NU, **TURBULENT)
                              for f, c in zip(foils, chord, strict=True)])  # fmt: skip
            for i in on:
                polars[i] = _between(s.at[i], at, table)
                self.turbulent[i] = _between(s.at[i], at, rough)
            self.stations.append((surf, at, chord, foils))
        self.polars = polars
        self.speed = speed

    def deflected(self, flap: int, deg: float):
        """Polars, thin-section zero-lift angles and moments with one flap at ``deg``."""
        lat, s = self.lat, self.lat.strip
        polars, a0, cm0 = self.polars.copy(), s.alpha0.copy(), s.cm0.copy()
        flap_id = lat.flap_ids[flap]
        for k, (surf, _, _, _) in enumerate(self.stations):
            for f in surf.flaps:
                if f.id != flap_id:
                    continue
                moved = np.abs(lat.d_normal[:, flap]).sum(1).reshape(lat.ns, lat.nc).max(1) > 1e-9
                on = np.flatnonzero(moved & (s.surface == k))
                if not len(on):
                    continue
                ends = np.linspace(s.at[on].min(), s.at[on].max(), 3)
                le, te, camber, thick = surf.sample(ends)
                axis = 1 if surf.span == "y" else 2
                p, q = (f.a, f.b) if f.a[axis] <= f.b[axis] else (f.b, f.a)
                x = np.interp(ends, [p[axis], q[axis]], [p[0], q[0]])
                hinge = np.clip((le[:, 0] - x) / (le[:, 0] - te[:, 0]), 0.3, 0.95)
                chord = np.linalg.norm(te - le, axis=1)
                table = np.stack(
                    [
                        _polar(_airfoil(c, t), self.speed * ch / NU, h, deg)
                        for c, t, ch, h in zip(camber, thick, chord, hinge, strict=True)
                    ]
                )
                h = np.interp(s.at[on], ends, hinge)
                th = np.arccos(1 - 2 * h)
                a0[on] -= (1 - (th - np.sin(th)) / np.pi) * deg * RAD
                cm0[on] -= 0.5 * np.sin(th) * (1 - np.cos(th)) * deg * RAD
                for i in on:
                    polars[i] = _between(s.at[i], ends, table)
        return polars, a0, cm0


def _between(x, grid, table):
    x = np.clip(x, grid[0], grid[-1])
    i = int(np.clip(np.searchsorted(grid, x) - 1, 0, len(grid) - 2))
    t = (x - grid[i]) / (grid[i + 1] - grid[i])
    return (1 - t) * table[i] + t * table[i + 1]


def _lookup(polars, alpha, alpha0, sweep):
    """Lift, drag and moment (each cases x strips) and the lift slope at local angles ``alpha``.

    A swept wing stalls at less lift, by about the cosine of the sweep (Raymer, *Aircraft Design*,
    ch. 12): the lift curve is shrunk by it about the zero-lift point, which keeps its slope."""
    alpha = alpha0 + (alpha - alpha0) / sweep
    x = np.clip((alpha / RAD - POLAR_ALPHA[0]) / (POLAR_ALPHA[1] - POLAR_ALPHA[0]), 0, 59.999)
    i = x.astype(int)
    t = x - i
    k = np.arange(polars.shape[0])
    lo, hi = polars[k, :, i], polars[k, :, i + 1]  # (cases, strips, 3)
    cl, cd, cm = np.moveaxis(lo + t[..., None] * (hi - lo), -1, 0)
    return cl * sweep, cd, cm, (hi - lo)[..., 0] / RAD


def laminar_change(free, turbulent, local, alpha0, sweep) -> np.ndarray:
    """Section drag with free transition minus that with a turbulent boundary layer (cases x
    strips), at the same lift. It fades out from 80 to 95 % of the section's highest lift: a
    separated flow has no laminar run left to speak of. Never positive: where NeuralFoil sees more
    drag, that is a bubble or the start of the stall, which the wind tunnel computes itself."""
    cl, cd, _, _ = _lookup(free, local, alpha0, sweep)
    cl = cl / sweep
    angle = (alpha0 + (local - alpha0) / sweep) / RAD  # of the section, as in ``_lookup``
    out = np.zeros_like(cl)
    for k in range(free.shape[0]):
        lift, drag = turbulent[k, 0], turbulent[k, 1]
        near = np.abs(POLAR_ALPHA) <= 16
        lo = int(np.argmin(np.where(near, lift, np.inf)))
        hi = int(np.argmax(np.where(near, lift, -np.inf)))
        rising = np.maximum.accumulate(lift[lo : hi + 1])
        most = np.where(cl[:, k] >= 0, free[k, 0].max(), -free[k, 0].min())
        share = np.clip((0.95 - np.abs(cl[:, k]) / most) / 0.15, 0.0, 1.0)
        # Beyond the stall the lift falls again, without the flow coming back.
        first = POLAR_ALPHA[int(np.argmin(np.where(near, free[k, 0], np.inf)))]
        last = POLAR_ALPHA[int(np.argmax(np.where(near, free[k, 0], -np.inf)))]
        share = share * ((angle[:, k] > first) & (angle[:, k] < last))
        at = np.interp(cl[:, k], rising, drag[lo : hi + 1])
        out[:, k] = share * np.minimum(cd[:, k] - at, 0.0)
    return out


# ------------------------------------------------------------------------------- solution
class Solver:
    def __init__(self, surfaces: list[Lifting], speed: float, ref: np.ndarray):
        self.lat = Lattice(surfaces)
        self.sec = Sections(self.lat, speed)
        self.ref = ref
        s = self.lat.strip
        # change of the strips' lift coefficients (speed 1 across the span) with decambering
        g = self.lat.g_decamber.reshape(self.lat.ns, self.lat.nc, self.lat.ns).sum(1)
        self.influence = 2 * g / s.chord[:, None]

    def solve(self, v, flap=None, deg=0.0):
        """Forces and moments (cases, 6) about ``ref`` over q = 1/2, and the decambering."""
        lat, s = self.lat, self.lat.strip
        polars, a0, cm0 = self.sec.polars, s.alpha0, s.cm0
        fl = None
        if flap is not None and deg:
            polars, a0, cm0 = self.sec.deflected(flap, deg)
            fl = np.zeros((len(v), len(lat.flap_ids)))
            fl[:, flap] = deg * RAD
        speed = lat.section_speed(v)
        base = lat.lift_coefficient(lat.circulation(v, flaps=fl), v)
        d = np.zeros_like(base)
        infl = np.diag(self.influence)[None] / speed
        for k in range(120):
            cl = base + d @ self.influence.T / speed
            local = cl / (2 * np.pi) + a0 - d
            want, _, _, slope = _lookup(polars, local, a0, s.sweep)
            jac = slope * (infl / (2 * np.pi) - 1) - infl
            d = d - (0.6 if k < 60 else 0.25) * (want - cl) / np.minimum(jac, -2.5)
            d = np.clip(d, -0.8, 0.8)
        g = lat.circulation(v, flaps=fl, decamber=d)
        cl = lat.lift_coefficient(g, v)
        local = cl / (2 * np.pi) + a0 - d
        _, cd, cm, _ = _lookup(polars, local, a0, s.sweep)
        f = lat.forces(g, v)
        force, moment = f.sum(1), np.cross(lat.mid - self.ref, f).sum(1)
        # induced drag from the wake instead of the sum over the panels
        near = -np.sum(force * v, axis=1)
        force = force + (near - lat.induced_drag(g))[:, None] * v
        # friction and form drag of the sections, along the flow across the span
        q = 0.5 * speed**2 * s.chord * s.width
        across = -(v[:, None] - (v @ s.span_dir.T)[..., None] * s.span_dir[None])
        drag = (q * cd / speed)[..., None] * across
        force = force + drag.sum(1)
        moment = moment + np.cross(s.quarter - self.ref, drag).sum(1)
        moment = moment + ((q * s.chord * (cm - cm0))[..., None] * s.span_dir[None]).sum(1)
        return np.concatenate([force, moment], axis=1), d

    def laminar(self, v, d) -> np.ndarray:
        """Drag (cases,) over q = 1/2 that the sections have less than
        with a turbulent boundary layer everywhere, at the same lift of every strip."""
        lat, s = self.lat, self.lat.strip
        speed = lat.section_speed(v)
        cl = lat.lift_coefficient(lat.circulation(v, decamber=d), v)
        local = cl / (2 * np.pi) + s.alpha0 - d
        change = laminar_change(self.sec.polars, self.sec.turbulent, local, s.alpha0, s.sweep)
        return np.sum(0.5 * speed**2 * s.chord * s.width * change, axis=1)

    def rate(self, v, d, axis, h, sign):
        """The same without the drag terms, turning at ``sign * h`` rad per unit length."""
        om = np.zeros((len(v), 3))
        om[:, axis] = sign * h
        g = self.lat.circulation(v, om, None, self.ref, d)
        f = self.lat.forces(g, v, om, self.ref)
        return np.concatenate([f.sum(1), np.cross(self.lat.mid - self.ref, f).sum(1)], axis=1)


def direction(alpha, beta):
    """Unit vector of the motion for angles in rad, (n, 3)."""
    a, b = np.broadcast_arrays(np.asarray(alpha, float), np.asarray(beta, float))
    return np.stack([np.cos(a) * np.cos(b), np.sin(b), np.sin(a) * np.cos(b)], axis=-1)


def to_coefficients(fm, alpha, S, b, c):
    """Body-axis force and moment over q -> [CD, CY, CL, Cl, Cm, Cn]."""
    sa, ca = np.sin(alpha), np.cos(alpha)
    x, y, z = fm[..., 0], fm[..., 1], fm[..., 2]
    return np.stack(
        [-(x * ca + z * sa) / S, y / S, (x * sa - z * ca) / S,
         fm[..., 3] / S / b, fm[..., 4] / S / c, fm[..., 5] / S / b], axis=-1,
    )  # fmt: skip


def bodies_load(spec: Spec, mesh: Mesh, v: np.ndarray, ref: np.ndarray, speed: float):
    """Fuselages (slender-body theory, cross-flow, friction) and everything else that is only
    in the way, over q = 1/2."""
    out = np.zeros((len(v), 6))
    here = airflow.counted(spec, mesh)
    for i, tri in airflow.solids(spec, mesh).items():
        p = tri.reshape(-1, 3)
        f = -0.5 * v * np.abs(v) * silhouettes(tri, 60)[0] * here.get(i, 1.0)
        out += np.concatenate([f, np.cross((p.min(0) + p.max(0)) / 2 - ref, f)], axis=1)
    for i in airflow.bodies(spec):
        b = spec.bodies[i]
        if b.role not in ("fuselage", "wheel", "skid", "other"):
            continue
        tri = mesh.triangles(i)
        verts, faces = mesh.body(i)
        size = np.ptp(verts, axis=0)
        center = (verts.max(0) + verts.min(0)) / 2
        if b.role != "fuselage" or size[0] < 1.5 * max(size[1], size[2]):
            front = silhouettes(tri, 60)[0]
            f = -0.5 * v * np.abs(v) * front * (0.8 if b.role == "wheel" else 1.0)
            out += np.concatenate([f, np.cross(center - ref, f)], axis=1)
            continue
        area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        from .mass import body_properties

        vol = body_properties(verts, faces)["volume"]
        fine = size[0] / np.sqrt(size[1] * size[2])
        k = max(0.0, 1 - fine**-1.1)
        munk = k * vol * v[:, :1] * np.stack([0 * v[:, 0], v[:, 2], -v[:, 1]], axis=1)
        re = speed * size[0] / NU
        cf = 0.455 / np.log10(re) ** 2.58 * (1 + 1.5 / fine**1.5 + 7 / fine**3)
        side = silhouettes(tri, 60)
        cross = np.linalg.norm(v[:, 1:], axis=1, keepdims=True)
        f = -0.5 * cf * area.sum() * v
        f[:, 1] -= 0.5 * 0.7 * side[0][1] * (cross * v[:, 1:2])[:, 0]
        f[:, 2] -= 0.5 * 0.7 * side[0][2] * (cross * v[:, 2:3])[:, 0]
        out += np.concatenate([f, munk + np.cross(center - ref, f)], axis=1)
    return out


def reference(surfaces: list[Lifting]) -> dict:
    p = surfaces[0].planform()
    x, _, z = p["quarter"]
    return {"S": p["area"], "b": p["span"], "c": p["mac"], "point": [float(x), 0.0, float(z)]}


def cruise_speed(mass: float, area: float) -> float:
    """Speed at a lift coefficient of 0.4, a comfortable cruise."""
    return float(np.sqrt(2 * mass * G0 / (RHO * area * 0.4)))


def fingerprint(spec: Spec, mesh: Mesh, solids: bool = False, parts: bool = True) -> str:
    """Changes when the shape or a control surface changes, not with weights or components inside.
    ``parts``: with the components that stick out; without, only with those switched on.
    ``solids``: also with the way drawn surfaces are cut out, which only the wind tunnel sees. The
    part before the dot stays the same then."""
    import hashlib

    h = hashlib.sha1(mesh.verts.astype(np.float32).tobytes())
    h.update(json.dumps([b.role for b in spec.bodies]).encode())
    h.update(json.dumps([(s.id, s.body, s.wing, s.hinge) for s in spec.surfaces]).encode())
    if more := airflow.choices(spec, mesh, parts):
        h.update(json.dumps(more).encode())
    drawn = [(s.id, s.gap) for s in spec.surfaces if s.body is None]
    more = hashlib.sha1(json.dumps(drawn).encode()).hexdigest()[:6]
    return h.hexdigest()[:16] + (f".{more}" if solids and drawn else "")


def outdated(aero: dict, spec: Spec, mesh: Mesh) -> bool:
    """Doesn't this table belong to the shape any more? Values that came with an aircraft, from
    measurements or literature, hold for all of it: components don't change them."""
    tunnel = aero["source"] == "tunnel"
    given = not tunnel and ("basis" in aero or "drag_area" in aero)
    return aero["fingerprint"] != fingerprint(spec, mesh, solids=tunnel, parts=not given)


def estimate(spec: Spec, mesh: Mesh, speed: float, progress=lambda share, text: None) -> dict:
    """The complete aerodynamic table (format: ``build.sweep_aero``)."""
    progress(0.05, "cutting the wings into sections")
    surfaces = lifting_surfaces(spec, mesh)
    even = symmetric(surfaces, spec, mesh)
    if even:
        surfaces = even_out(surfaces)
    r = reference(surfaces)
    S, b, c, ref = r["S"], r["b"], r["c"], np.array(r["point"])
    progress(0.15, "computing the airfoil sections")
    solver = Solver(surfaces, speed, ref)
    lat = solver.lat
    a = ALPHA * RAD
    betas = BETA if even else np.r_[-BETA[:0:-1], BETA]
    progress(0.35, "angles of attack and sideslip")
    aa, bb = np.meshgrid(a, betas * RAD, indexing="ij")
    v = direction(aa.ravel(), bb.ravel())
    fm, d = solver.solve(v)
    fm = fm + bodies_load(spec, mesh, v, ref, speed)
    static = to_coefficients(2 * fm, aa.ravel(), S, b, c).reshape(len(a), len(betas), 6)
    if even:
        static[:, 0, [1, 3, 5]] = 0.0
        odd = np.array([1, -1, 1, -1, 1, -1.0])
        static = np.concatenate([static[:, :0:-1] * odd, static], axis=1)
        betas = np.r_[-BETA[:0:-1], BETA]
    j0 = int(np.argmin(np.abs(betas)))

    progress(0.6, "damping")
    v0, d0 = direction(a, 0.0 * a), d.reshape(len(a), -1, lat.ns)[:, 0 if even else j0]
    rates = np.zeros((len(a), 3, 6))
    for k, length in enumerate((b, c, b)):
        h = 0.02
        up, dn = (solver.rate(v0, d0, k, 2 * h / length, s) for s in (1, -1))
        rates[:, k] = to_coefficients((up - dn) / h, a, S, b, c)
    # A stalled wing damps less: scale with the lift slope of the real wing over the ideal one.
    slope = np.gradient(static[:, j0, 2], a)
    keep = np.clip(slope / max(np.median(slope[(ALPHA > -5) & (ALPHA < 7)]), 0.1), 0.3, 1.0)
    rates *= keep[:, None, None]

    laminar = 2 * solver.laminar(v0, d0) / S

    tables = np.zeros((len(lat.flap_ids), len(a), len(DELTA), 6))
    base = fm.reshape(len(a), -1, 6)[:, 0 if even else j0]
    base = base - bodies_load(spec, mesh, v0, ref, speed)
    for i in range(len(lat.flap_ids)):
        progress(0.65 + 0.3 * i / max(len(lat.flap_ids), 1), "control surfaces")
        for k, deg in enumerate(DELTA):
            if deg:
                tables[i, :, k] = to_coefficients(
                    2 * (solver.solve(v0, i, deg)[0] - base), a, S, b, c
                )

    if even:
        tables = _mirrored(tables, [f for s in surfaces for f in s.flaps])

    k4 = int(np.argmin(np.abs(ALPHA - 4)))
    g = lat.circulation(v0[k4 : k4 + 1], decamber=d0[k4 : k4 + 1])
    gd = 2 * lat.induced_drag(g)[0] / S
    f = lat.forces(g, v0[k4 : k4 + 1]).sum(1)[0]
    cl = 2 * (f[0] * np.sin(a[k4]) - f[2] * np.cos(a[k4])) / S
    e = float(np.clip(cl**2 / (np.pi * b * b / S * max(gd, 1e-9)), 0.5, 1.3))
    tri = airflow.triangles(spec, mesh)
    area, center = silhouettes(tri)
    if even:
        center[:, 1] = 0.0
    w = surfaces[0]
    half = 0.5 * (w.le + w.te)
    outer = np.abs(w.at) > 0.2 * np.abs(w.at).max()
    sweep = np.polyfit(np.abs(w.at[outer]), half[outer, 0], 1)[0]
    progress(1.0, "done")
    return {
        "format": 1,
        "source": "estimate",
        "fingerprint": fingerprint(spec, mesh),
        "speed": float(speed),
        "notes": notes(surfaces),
        "reference": r,
        "symmetric": bool(even),
        "alpha_deg": ALPHA.tolist(),
        "beta_deg": betas.tolist(),
        "static": np.round(static, 6).tolist(),
        "rates": np.round(rates, 6).tolist(),
        "laminar": np.round(laminar, 6).tolist(),  # already in ``static``; for the wind tunnel
        "delta_deg": DELTA.tolist(),
        "surfaces": dict(zip(lat.flap_ids, np.round(tables, 6).tolist(), strict=True)),
        "plates": {"area": (area / S).tolist(), "center": (center - ref).tolist()},
        "e": e,
        "z_wing": float(np.average(w.le[:, 2], weights=w.chord)),
        "sweep_c2_deg": float(np.degrees(np.arctan(-sweep))),
    }


def _mirrored(tables: np.ndarray, flaps: list[Flap]) -> np.ndarray:
    """Make the tables of left and right partners exact mirror images."""
    odd = np.array([1, -1, 1, -1, 1, -1.0])
    out = tables.copy()
    for i, f in enumerate(flaps):
        mine = np.stack([f.a, f.b]) * np.array([1, -1, 1])
        for j, g in enumerate(flaps):
            other = np.stack([g.a, g.b])
            gap = min(np.abs(mine - other).max(), np.abs(mine[::-1] - other).max())
            if gap < 0.01:
                # Rudders all move to the same side, so in the mirror to the other one. (On the
                # centre line a rudder is its own partner.)
                upright = abs(hinge_axis(f.a, f.b)[1]) <= 0.3
                t = tables[j][:, ::-1] if upright else tables[j]
                out[i] = 0.5 * (tables[i] + t * odd)
                break
    return out


def run(name: str, progress=lambda share, text: None, parts: bool = True) -> dict:
    """Estimate an aircraft of the hangar and store the result. ``parts``: with the components that
    stick out; without for tables that get values from elsewhere (``outdated``)."""
    from .build import total_mass

    spec, mesh = store.load(name), store.load_mesh(name)
    if mesh is None:
        raise EstimateError("import a model first")
    if not parts:
        spec = airflow.bare(spec)
    area = reference(lifting_surfaces(spec, mesh))["S"]
    speed = spec.cruise_speed or cruise_speed(max(total_mass(spec, mesh).mass, 0.05), area)
    out = estimate(spec, mesh, speed, progress)
    store.take(name)
    store.write_text(store.folder(name) / "aero_estimate.json", json.dumps(out))
    return out


def main(argv=None):
    """Worker process for the editor: one JSON line per step of progress."""
    say = lambda **kw: print(json.dumps(kw), flush=True)
    args = argv or sys.argv[1:]
    if argv is None:
        polite()
    try:
        if len(args) > 1:
            store.set_root(args[1])
        run(args[0], lambda share, text: say(progress=round(share, 2), text=text))
    except ModuleNotFoundError as e:
        if e.name not in ("aerosandbox", "neuralfoil"):
            raise
        say(error="The section data need AeroSandbox: uv sync --extra editor")
    except (EstimateError, ValueError, KeyError) as e:
        say(error=str(e))


if __name__ == "__main__":
    main()
