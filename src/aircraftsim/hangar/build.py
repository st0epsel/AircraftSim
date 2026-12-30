"""From an entered aircraft to a flying one: masses, drive, aerodynamics, contacts, checks."""

from __future__ import annotations

import dataclasses
import hashlib
import math
from functools import lru_cache

import jax.numpy as jnp
import numpy as np

from ..aircraft import AircraftEntry, quad_x250
from ..fdm.ground import MU_ROLL_GRASS, concat_contacts, make_contacts
from ..fdm.models.airframe import FUNCTIONS, Airframe, BodyDrag, BodyTable, Law, Tilts
from ..fdm.models.assembled import PlateBody, SweepAero
from ..fdm.models.fixed_wing import FixedWingGains
from ..fdm.power import (
    LIPO_CHARGE,
    LIPO_VOLTS,
    Battery,
    ElectricDrive,
    LinearDrive,
    motor_lag,
)
from ..sim.crash import CrashLimits
from . import airflow, hover, ranges, setups
from . import mass as masses
from . import spec as store
from .parts import rotor_inertia
from .spec import Part, Spec, Surface
from .stl import Mesh
from .surfaces import hinge_axis, host, silhouettes

RAD = np.pi / 180
G0, RHO = 9.80665, 1.225
V_NOMINAL = 3.7  # per cell, for a drive without a modelled battery


class BuildError(ValueError):
    """The aircraft can't fly yet; the message says what is missing."""


def f(x):
    return jnp.asarray(np.asarray(x, dtype=float), dtype=jnp.result_type(float))


# -------------------------------------------------------------------------------- weight
def mass_items(spec: Spec, mesh: Mesh | None) -> list[tuple[str, masses.MassItem]]:
    out = []
    for i, b in enumerate(spec.bodies if mesh is not None else []):
        if b.weighs and (b.mass > 0 or b.computed):
            out.append((b.name, masses.body_item(b, *mesh.body(i))))
    for p in spec.parts:
        if p.weighs and p.mass > 0:
            out.append((p.name, masses.box(p.mass, p.pos, p.size, p.turned)))
        if p.propeller and p.propeller.weighs and p.propeller.mass > 0:
            d = p.propeller.diameter
            out.append(
                (p.propeller.name, masses.box(p.propeller.mass, p.hub(), (0.01, d / 2, d / 2)))
            )
    return out


def weighed(spec: Spec, mesh: Mesh | None) -> Spec:
    """The spec with the weights that follow from materials filled in."""
    if mesh is None or not any(b.computed for b in spec.bodies):
        return spec
    bodies = [
        b.model_copy(update={"mass": round(masses.body_item(b, *mesh.body(i)).mass, 6)})
        if b.computed else b
        for i, b in enumerate(spec.bodies)
    ]  # fmt: skip
    return spec.model_copy(update={"bodies": bodies})


def total_mass(spec: Spec, mesh: Mesh | None) -> masses.MassItem:
    return masses.total([m for _, m in mass_items(spec, mesh)])


# -------------------------------------------------------------------------------- drive
def motor_constants(p: Part, esc: Part | None) -> dict:
    d = p.data
    k = 60.0 / (2 * np.pi * d["kv"])
    limits = [x.data["i_max"] for x in (p, esc) if x is not None and x.data.get("i_max")]
    prop = p.propeller
    if prop is None:
        raise BuildError(f"{p.name}: choose a propeller")
    return {
        "K": k,
        "R": max(d.get("R", 0.08), 1e-3) + (esc.data.get("R", 0.005) if esc else 0.005),
        "i0": d.get("i0", 0.5),
        "I_max": min(limits, default=60.0),
        "J": rotor_inertia(p.mass, d.get("diameter", p.size[1]), prop.mass, prop.diameter),
        "D": prop.diameter,
        "CT": np.array(prop.CT),
        "CQ": np.array(prop.CP) / (2 * np.pi),
    }


def motors(spec: Spec) -> list[dict]:
    """Electrical data per motor; the n-th motor hangs on the n-th ESC, or on the last one."""
    escs = spec.of("esc")
    return [
        motor_constants(m, escs[min(i, len(escs) - 1)] if escs else None)
        for i, m in enumerate(spec.of("motor"))
    ]


def engines(spec: Spec) -> list[Part]:
    """Everything that pulls or pushes: motors, or simple thrust units instead."""
    ms, simple = spec.of("motor"), spec.of("thruster")
    if ms and simple:
        raise BuildError("use either motors or simple thrust units, not both")
    return ms or simple


def battery(spec: Spec) -> Battery | None:
    b = spec.of("battery")
    if not b:
        return None
    d = b[0].data
    # Packs in parallel: capacities add up, resistances are shared.
    n = len([x for x in b if x.data["cells"] == d["cells"]])
    return Battery.make(d["cells"], n * d["capacity"], d["R"] / n, d.get("v_cut", 3.3))


def aux_current(spec: Spec) -> float:
    return 0.2 + 0.1 * len(spec.of("servo"))


def thrust_fade(p: Part) -> float:
    """A simple thrust unit loses this share of its thrust per m/s of airspeed."""
    v0 = p.data.get("v0", 0.0)
    return 1.0 / v0 if v0 > 0 else 0.0


def drive(spec: Spec, cg: np.ndarray, with_battery: bool = True) -> ElectricDrive | LinearDrive:
    if simple := engines(spec) if spec.of("thruster") else []:
        get = lambda k, other: f([p.data.get(k, other) for p in simple])
        return LinearDrive(
            pos=f([p.hub() - cg for p in simple]), axis=f([p.axis for p in simple]),
            T0=get("t0", 0.0), T1=get("t1", 10.0), tau=get("lag", 0.05), D=get("diameter", 0.2),
            fade=f([thrust_fade(p) for p in simple]),
        )  # fmt: skip
    ms, parts = motors(spec), spec.of("motor")
    batt = battery(spec)
    if not ms:
        raise BuildError("the aircraft has no motor")
    if batt is None:
        raise BuildError("the aircraft has no battery")
    col = lambda k: f([m[k] for m in ms])
    return ElectricDrive(
        pos=f([p.hub() - cg for p in parts]),
        axis=f([p.axis for p in parts]),
        spin=f([-1.0 if p.reverse else 1.0 for p in parts]),
        D=col("D"), CT=col("CT"), CQ=col("CQ"), K=col("K"), R=col("R"), i0=col("i0"),
        I_max=col("I_max"), J_rotor=col("J"), I_aux=f(aux_current(spec)),
        V_const=f(float(batt.cells) * V_NOMINAL), battery=batt if with_battery else None,
    )  # fmt: skip


def operating_point(m: dict, volts: float, throttle: float, speed: float = 0.0) -> dict:
    """Steady state of one motor (plain numbers, for the editor)."""
    k = 1 / (2 * np.pi)

    def state(w):
        x = np.array([(k * m["D"] * w) ** 2, k * m["D"] * w * speed, speed**2])
        i = np.clip((throttle * volts - m["K"] * w) / m["R"], 0.0, m["I_max"])
        return i, RHO * m["D"] ** 2 * m["CT"] @ x, RHO * m["D"] ** 3 * m["CQ"] @ x

    lo, hi = 0.0, 1.5 * volts / m["K"]
    for _ in range(50):
        w = 0.5 * (lo + hi)
        i, _, q = state(w)
        lo, hi = (w, hi) if m["K"] * (i - m["i0"]) > q else (lo, w)
    i, t, q = state(w)
    duty = (m["K"] * w + m["R"] * i) / volts
    return {"speed": w, "current": i, "thrust": t, "torque": q, "battery_current": i * duty}


def full_throttle(
    spec: Spec, throttle: float = 1.0, speed: float = 0.0, charge=0.8, which=None
) -> dict:
    """All motors together on the sagging battery, or only some (``which``: one flag each)."""
    which = [True] * len(engines(spec)) if which is None else which
    if simple := engines(spec) if spec.of("thruster") else []:
        simple = [p for p, w in zip(simple, which, strict=True) if w]
        left = [max(1.0 - speed * thrust_fade(p), 0.0) for p in simple]
        a, b = (
            sum(p.data.get(k, d) * s for p, s in zip(simple, left, strict=True))
            for k, d in (("t0", 0.0), ("t1", 10.0))
        )
        return {"thrust": a + throttle * (b - a)}
    b, ms = battery(spec), motors(spec)
    if b is None or not ms or not any(which):
        return {}
    ms = [m for m, w in zip(ms, which, strict=True) if w]
    v0 = float(b.cells) * float(np.interp(charge, LIPO_CHARGE, LIPO_VOLTS))
    v, r = v0, float(b.R)
    for _ in range(25):
        ops = [operating_point(m, v, throttle, speed) for m in ms]
        amps = sum(o["battery_current"] for o in ops) + aux_current(spec)
        v = 0.5 * v + 0.5 * max(v0 - r * amps, 0.5 * v0)
    return {
        "thrust": sum(o["thrust"] for o in ops), "current": amps, "voltage": v,
        "motor_current": max(o["current"] for o in ops), "rpm": ops[0]["speed"] * 30 / np.pi,
        "speeds": [o["speed"] for o in ops], "each": [o["thrust"] for o in ops],
    }  # fmt: skip


# ------------------------------------------------------------------------ control surfaces
def effect_signs(s: Surface, cg: np.ndarray) -> dict[str, float]:
    """Direction in which a positive deflection turns the aircraft, as mixer signs: which
    deflection makes it roll right, pitch down (Beard's elevator), yaw left (his rudder), and
    lift more."""
    a, b = np.array(s.hinge)
    push = np.cross(hinge_axis(a, b), [1.0, 0.0, 0.0])  # the air pushes against the moving edge
    m = np.cross(0.5 * (a + b) - cg, push)
    sign = lambda v: 1.0 if v >= 0 else -1.0
    k = -1.0 if s.invert else 1.0
    return {
        "roll": k * sign(m[0]), "pitch": -k * sign(m[1]), "yaw": -k * sign(m[2]),
        "flap": -k * sign(push[2]),
    }  # fmt: skip


def mixer(spec: Spec, cg: np.ndarray) -> np.ndarray:
    rows = []
    for s in spec.surfaces:
        e = effect_signs(s, cg)
        rows.append([e[k] * getattr(s, k) for k in ("roll", "pitch", "yaw", "flap")])
    return np.array(rows).reshape(-1, 4)


def wash(spec: Spec) -> np.ndarray:
    """Share of each surface (along its hinge) in the jet behind each propeller."""
    found = engines(spec)
    out = np.zeros((len(spec.surfaces), len(found)))
    for i, s in enumerate(spec.surfaces):
        a, b = np.array(s.hinge)
        pts = a + np.linspace(0, 1, 41)[:, None] * (b - a)
        for j, m in enumerate(found):
            d = m.propeller.diameter if m.propeller else m.data.get("diameter", 0.0)
            if d:
                ax = m.axis
                r = pts - m.hub()
                back = -(r @ ax)
                off = np.linalg.norm(r + back[:, None] * ax, axis=1)
                out[i, j] = np.mean((back > 0) & (off < 0.42 * d))
    return out


def motor_moves(spec: Spec, v: Airframe | None = None) -> list[dict]:
    """How each motor answers the sticks, for showing it: name of its place, sense of rotation
    about the thrust line, and whether roll right, pitch back and yaw right speed it up."""
    ms = engines(spec)
    if not ms:
        return []
    lifts = hover.lifting(spec) & spec.hovers
    ahead = hover.forward(spec) | (not spec.hovers)
    mid = (
        np.mean([m.pos for m in ms], axis=0)
        if not lifts.any()
        else np.mean([m.pos for m, x in zip(ms, lifts, strict=True) if x], axis=0)
    )
    reach = max(np.ptp([m.pos[1] for m in ms]), np.ptp([m.pos[0] for m in ms]), 1e-3)
    try:
        factors = np.asarray(v.torque_factors()).T if v is not None and v.hovers else None
    except (AttributeError, ValueError):
        factors = None
    out = []
    for i, m in enumerate(ms):
        x, y = (np.array(m.pos) - mid)[:2] / reach
        side = "" if abs(y) < 0.05 else "right" if y > 0 else "left"
        along = "" if abs(x) < 0.05 or not lifts[i] else "front" if x > 0 else "rear"
        words = " ".join(w for w in (along, side) if w)
        name = words if spec.hovers and not spec.glides else f"Motor {words}".strip()
        if factors is not None:
            mix = factors[i]
        else:  # not built yet: from its place
            mix = np.array([-np.sign(y), np.sign(x), -1.0 if m.reverse else 1.0]) * lifts[i]
        mount = hover.mount_of(spec, m)
        out.append({"id": m.id, "name": name or m.name, "turn": -1.0 if m.reverse else 1.0,
                    "mix": [round(float(k), 3) for k in mix], "lift": bool(lifts[i]),
                    "forward": bool(ahead[i]),
                    "servo": hover.leader(spec, mount).id if mount else None})  # fmt: skip
    return out


# -------------------------------------------------------------------------- aerodynamics
NO_WAY_AHEAD = (
    "for wing flight it needs a motor that points ahead or can tilt there. If it is a quad without "
    "a wing, choose the role “other” for the bodies marked as wing. The wind tunnel doesn't need "
    "one: it measures the drag of a quad from every side"
)


def sweep_aero(aero: dict, spec: Spec, cg: np.ndarray) -> SweepAero:
    r = aero["reference"]
    missing = [s.name for s in spec.surfaces if s.id not in aero["surfaces"]]
    if missing:
        raise BuildError(
            f"the aerodynamics don't know {', '.join(missing)} yet: compute them again"
        )
    ref = np.array(r["point"]) - cg
    more = aero.get("by_speed")
    by_speed = {"speed_grid": f(more["speeds"]), "by_speed": f(more["change"])} if more else {}
    return SweepAero(
        S=f(r["S"]), b=f(r["b"]), c=f(r["c"]), ref=f(ref),
        alpha_grid=f(np.radians(aero["alpha_deg"])), beta_grid=f(np.radians(aero["beta_deg"])),
        static=f(aero["static"]), rates=f(aero["rates"]),
        delta_grid=f(np.radians(aero["delta_deg"])),
        surfaces=f([aero["surfaces"][s.id] for s in spec.surfaces]), wash=f(wash(spec)),
        plates=PlateBody(
            f(aero["plates"]["area"]), f(aero["plates"]["center"]), f(r["b"] ** 2 / r["S"])
        ),
        e=f(aero["e"]), k_ge=f(1.0), z_wing=f(aero["z_wing"] - cg[2]),
        sweep_c2=f(math.radians(aero["sweep_c2_deg"])), **by_speed,
    )  # fmt: skip


def _over(alpha_deg, aero: dict, table) -> np.ndarray:
    """A table (alphas, ...) at other angles of attack."""
    t = np.array(table)
    flat = t.reshape(len(t), -1)
    out = np.stack([np.interp(alpha_deg, aero["alpha_deg"], c) for c in flat.T], -1)
    return out.reshape(*np.shape(alpha_deg), *t.shape[1:])


def _straight(aero: dict) -> np.ndarray:
    """The static table at beta = 0."""
    return np.array(aero["static"])[:, int(np.argmin(np.abs(aero["beta_deg"])))]


def longitudinal(aero: dict, cg: np.ndarray) -> dict:
    """Curves about the CG at beta = 0, neutral point, static margin, stall."""
    r = aero["reference"]
    a = np.array(aero["alpha_deg"])
    k = _straight(aero)
    cd, cl, cm = k[:, 0], k[:, 2], k[:, 4]
    sa, ca = np.sin(a * RAD), np.cos(a * RAD)
    cx, cz = -cd * ca + cl * sa, -cd * sa - cl * ca
    dx, dz = r["point"][0] - cg[0], r["point"][2] - cg[2]
    cm_cg = cm + (dz * cx - dx * cz) / r["c"]
    use = (a >= -4) & (a <= 7)
    slope = np.polyfit(a[use] * RAD, cl[use], 1)[0]
    margin = -np.polyfit(cl[use], cm_cg[use], 1)[0]
    return {
        "alpha": a, "CL": cl, "CD": cd, "Cm": cm_cg, "CLa": float(slope),
        "margin": float(margin), "x_np": float(cg[0] - margin * r["c"]),
        "CLmax": float(cl.max()), "alpha_stall": float(a[int(np.argmax(cl))]),
    }  # fmt: skip


def level_flight(spec: Spec, aero: dict, m: masses.MassItem, speed: float) -> dict | None:
    """Angle of attack and elevator for steady level flight, from the tables; None if there is
    no such state within the travel of the surfaces."""
    r, cg = aero["reference"], m.center
    qs = 0.5 * RHO * speed**2 * r["S"]
    need = m.mass * G0 / qs
    mix = mixer(spec, cg)
    a = np.linspace(-8, 20, 113)
    base = _over(a, aero, _straight(aero))
    tables = [_over(a, aero, aero["surfaces"][s.id]) for s in spec.surfaces]
    grid = np.array(aero["delta_deg"])
    dx, dz = r["point"][0] - cg[0], r["point"][2] - cg[2]
    found = []
    for de in np.linspace(-spec.control.pitch, spec.control.pitch, 61):
        k = base
        for s, row, t in zip(spec.surfaces, mix, tables, strict=True):
            d = np.clip(row[1] * de, max(-s.up, grid[0]), min(s.down, grid[-1]))
            j = int(np.clip(np.searchsorted(grid, d) - 1, 0, len(grid) - 2))
            w = (d - grid[j]) / (grid[j + 1] - grid[j])
            k = k + (1 - w) * t[:, j] + w * t[:, j + 1]
        top = int(np.argmax(k[:, 2]))
        if not k[0, 2] < need < k[top, 2]:
            continue
        alpha = float(np.interp(need, k[: top + 1, 2], a[: top + 1]))
        cd, _, cl, _, cm, _ = (float(np.interp(alpha, a, c)) for c in k.T)
        sa, ca = math.sin(alpha * RAD), math.cos(alpha * RAD)
        cx, cz = -cd * ca + cl * sa, -cd * sa - cl * ca
        cm += (dz * cx - dx * cz + _thrust_arm(spec, cg) * cd) / r["c"]
        found.append((cm, float(de), alpha, cd * qs))
    if len(found) < 2 or not min(x[0] for x in found) <= 0 <= max(x[0] for x in found):
        return None
    cm, de, alpha, drag = np.array(sorted(found)).T
    return {k: float(np.interp(0, cm, v)) for k, v in
            (("elevator", de), ("alpha", alpha), ("drag", drag))}  # fmt: skip


def _thrust_arm(spec: Spec, cg) -> float:
    """Nose-up moment per newton of thrust shared by the motors that drive it forwards [m]."""
    pos, axis = hover.at_angles(spec, hover.tilts(spec)["wing"])
    use = hover.forward(spec) if spec.hovers else np.ones(len(pos), bool)
    return float(np.cross(pos - cg, axis)[use, 1].mean()) if use.any() else 0.0


# ------------------------------------------------------------------------------- contacts
def _lowest(v: np.ndarray, keep: np.ndarray) -> np.ndarray | None:
    return v[keep][np.argmax(v[keep][:, 2])] if keep.any() else None


def contact_points(spec: Spec, mesh: Mesh) -> list[tuple[str, str, np.ndarray]]:
    """(name, "wheel" | "belly" | "structure", point) in editor axes."""
    out = []
    gear = [i for i, b in enumerate(spec.bodies) if b.role in ("wheel", "skid")]
    # Wheels and skids are made for landing. Everything else is a point that takes damage.
    rest = [mesh.body(i)[0] for i in range(len(mesh)) if i not in gear]
    v = np.concatenate(rest) if rest else mesh.verts
    lo, hi = v.min(0), v.max(0)
    half = max(hi[1], -lo[1])
    for i in gear:
        w = mesh.body(i)[0]
        c = (w.max(0) + w.min(0)) / 2
        name, kind = spec.bodies[i].name, "wheel" if spec.bodies[i].role == "wheel" else "belly"
        out.append((name, kind, np.array([c[0], c[1], w[:, 2].max()])))
    x_mid = (lo[0] + hi[0]) / 2
    middle = np.abs(v[:, 1]) < 0.15 * half
    names = [
        ("belly (front)", middle & (v[:, 0] > x_mid)),
        ("belly (rear)", middle & (v[:, 0] <= x_mid)),
    ]
    for side, name in ((-1, "left"), (1, "right")):
        y = side * v[:, 1] / half
        names.append((f"{name} wing underside", (y > 0.3) & (y < 0.6)))
    for name, keep in names:
        p = _lowest(v, keep)
        if p is not None:
            out.append((name, "belly" if not gear else "structure", p))
    for k, name in ((np.argmin(v[:, 1]), "left wing tip"), (np.argmax(v[:, 1]), "right wing tip"),
                    (np.argmax(v[:, 0]), "nose"), (np.argmin(v[:, 0]), "tail"),
                    (np.argmin(v[:, 2]), "top")):  # fmt: skip
        out.append((name, "structure", v[k]))
    return out


def contacts(points, spec: Spec, m: masses.MassItem, size: float):
    """Contact parameters and crash limits. ``size``: length that sets how far things give."""
    order = {"wheel": 0, "belly": 1, "structure": 2}
    points = sorted(points, key=lambda p: order[p[1]])
    wheels = [p for p in points if p[1] == "wheel"]
    groups, names, gear = [], [], []
    kinds = (
        ("wheel", MU_ROLL_GRASS, 0.8, 0.012),
        ("belly", 0.35, 0.5, 0.007),
        ("structure", 0.5, 0.5, 0.005),
    )
    for kind, mu, mu_lat, give in kinds:
        ps = [p for p in points if p[1] == kind]
        if not ps:
            continue
        steer = np.zeros(len(ps))
        if kind == "wheel" and len(ps) == 3:  # the one on the centre line steers
            i = int(np.argmin([abs(p[2][1]) for p in ps]))
            steer[i] = 0.35 if ps[i][2][0] > m.center[0] else -0.35
        n = max(len(ps), 3)
        groups.append(
            make_contacts(
                [p[2] - m.center for p in ps], m.mass, static_deflection=max(give * size, 0.003),
                zeta=0.9, load_share=[1.0 / n] * len(ps), mu_roll=mu, mu_lat=mu_lat,
                mu_brake=0.4 if kind == "wheel" else 0.0, steer_gain=steer,
            )
        )  # fmt: skip
        names += [p[0] for p in ps]
        gear += [kind != "structure"] * len(ps)
    crash = CrashLimits(tuple(names), tuple(gear), 2.5 if wheels else 2.0, 1.5, 14.0)
    return concat_contacts(*groups), crash


# ------------------------------------------------------------------------------- vehicle
def drag_areas(spec: Spec, mesh: Mesh | None, aero: dict | None) -> np.ndarray:
    """Drag coefficient times area seen from the front, the side and the top [m^2]."""
    if aero and "drag_area" in aero:
        from .estimate import outdated

        # Values that came with the aircraft hold until its shape is changed.
        if aero["source"] == "tunnel" or not outdated(aero, spec, mesh):
            return np.array(aero["drag_area"])
    if mesh is None or not len(mesh):
        return np.array([0.012, 0.012, 0.025]) * (arm(spec) / 0.125) ** 2
    tri = airflow.triangles(spec, mesh)
    if not len(tri):
        raise BuildError("nothing is in the airflow")
    return silhouettes(tri, 100)[0] * np.array([1.0, 1.0, 1.1])


def arm(spec: Spec) -> float:
    """Mean distance of the lifting motors from their middle [m]."""
    p = np.array([m.pos for m in engines(spec)])[hover.lifting(spec)]
    return float(np.linalg.norm((p - p.mean(0))[:, :2], axis=1).mean())


def body_aero(spec: Spec, mesh: Mesh | None, aero: dict | None, cg: np.ndarray):
    """Without a wing: from the wind tunnel, or drag areas."""
    damping = f([2e-4 * (arm(spec) / 0.125) ** 4] * 3)
    if aero and "body" in aero:
        t = aero["body"]
        return BodyTable(
            S=f(t["S"]), c=f(t["c"]), ref=f(np.array(t["point"]) - cg),
            alpha_grid=f(np.radians(t["alpha_deg"])), beta_grid=f(np.radians(t["beta_deg"])),
            table=f(t["table"]), rot_damping=damping,
        )  # fmt: skip
    return BodyDrag(cd_area=f(drag_areas(spec, mesh, aero)), rot_damping=damping)


def _hovering(spec: Spec, m: masses.MassItem, prop) -> dict:
    """What the controller knows about the lifting motors."""
    ms, up = engines(spec), hover.lifting(spec)
    n, t = len(ms), hover.tilts(spec)
    electric = isinstance(prop, ElectricDrive)
    if electric:
        k_t = np.array(prop.CT[:, 0] * RHO * prop.D**4) / (4 * np.pi**2)
        k_q = np.array(prop.CQ[:, 0] * RHO * prop.D**5) / (4 * np.pi**2)
        full = full_throttle(spec, charge=1.0, which=up)
        top = np.zeros(n)
        top[up] = k_t[up] * np.array(full["speeds"]) ** 2
        ratio = k_q / k_t
    else:
        top, ratio = np.where(up, np.array(prop.T1), 0.0), np.zeros(n)
    weight = m.mass * G0
    load = np.where(up, weight / up.sum(), 0.0)
    for _ in range(3):  # the servos turn what the motors carry
        b = hover.effect(spec, m.center, ratio, load)
        alloc = hover.share(b, np.maximum(top, 1e-6), len(t["hover"]))
        load = np.where(up, alloc[:n, 0] * weight, 0.0)
    if (load[up] <= 0).any():
        raise BuildError("the centre of gravity isn't between the lifting motors")
    if (load[up] > 0.9 * top[up]).any():
        raise BuildError("too heavy: the motors can't lift it")
    if electric:
        w = np.sqrt(load[up] / k_t[up])
        col = lambda x: np.array(x)[up]
        lag = motor_lag(col(prop.K), col(prop.R), col(prop.J_rotor), k_q[up], w) + ESC_LAG
    else:
        lag = np.array(prop.tau)[up]
    return {"alloc": alloc, "top": top, "lag": float(np.mean(lag)),
            "total": float(np.min(top[up] / alloc[:n, 0][up]))}  # fmt: skip


ESC_LAG = 0.005  # [s]


def airframe(
    spec: Spec, mesh: Mesh | None, aero: dict | None, with_battery: bool = True
) -> tuple[Airframe, CrashLimits]:
    """The aircraft as a vehicle, whatever it can do. ``law`` holds what follows from its parts;
    a control setup goes on top (``setups.law``)."""
    hovers, glides = spec.hovers, spec.glides
    m = total_mass(spec, mesh)
    ms = engines(spec)
    if not ms:
        raise BuildError("the aircraft has no motor")
    if not hovers and not glides:
        raise BuildError(f"it can't fly yet: no body is a wing, and to hover {hover.why_not(spec)}")
    if glides and mesh is None:
        raise BuildError("import a model first")
    if glides and aero is None:
        raise BuildError("the aerodynamics are missing: run the quick estimate")
    surf, servos, t = spec.surfaces, hover.servos(spec), hover.tilts(spec)
    n, nt, nm = len(surf), len(servos), len(ms)
    if glides and not hovers and not n:
        raise BuildError("the aircraft has no control surface")
    prop = drive(spec, m.center, with_battery)
    lift = hover.lifting(spec).astype(float) if hovers else np.zeros(nm)
    ahead = hover.forward(spec).astype(float) if hovers else np.ones(nm)
    if hovers and glides and not ahead.any():
        raise BuildError(NO_WAY_AHEAD)
    if not glides:
        ahead = 0.0 * ahead

    k = spec.control
    mix = np.zeros((n + nt + nm, len(FUNCTIONS)))
    at = FUNCTIONS.index
    full = np.array([k.roll, -k.pitch, -k.yaw, k.flap]) * RAD
    mix[:n, [at("roll"), at("pitch"), at("yaw"), at("flaps")]] = mixer(spec, m.center) * full
    if hovers and glides:
        mix[n : n + nt, at("transition")] = t["wing"] - t["hover"]
    mix[n + nt :, at("throttle")] = 1.0
    own = [s.neutral * RAD for s in surf] if k.trim == "own" else [0.0] * n
    zero = np.concatenate([own, t["hover"] if hovers else t["wing"], np.zeros(nm)])

    if hovers:
        h = _hovering(spec, m, prop)
    else:
        h = {"alloc": np.zeros((nm + nt, 4)), "top": np.ones(nm), "lag": 0.03, "total": 1.0}
    speeds = [8.0, 12.0]
    if glides:
        stall = flight_speeds(spec, m.mass, aero)["stall"]
        speeds = [0.8 * stall, 1.2 * stall]
        c, crash = contacts(contact_points(spec, mesh), spec, m, aero["reference"]["b"])
    else:
        c, crash = hover_contacts(spec, mesh, m)
    from .controllers import DEFAULT, gains, load

    design = load(DEFAULT)
    base = dataclasses.replace(
        quad_x250.build().gains, inertia_est=f(m.inertia), thrust_max_est=f(h["total"])
    )
    wing = {k: x[2] for k, x in setups.WING.items()}
    law = Law(
        direct=f(0.0), lock=f(-1.0), mix=f(mix), zero=f(zero), hover=gains(design, base),
        wing=FixedWingGains(
            da_max=f(max(k.roll, 0.1) * RAD), de_max=f(max(k.pitch, 0.1) * RAD),
            dr_max=f(max(k.yaw, 0.1) * RAD), flap_max=f(k.flap * RAD),
            phi_max=f(wing["bank_max"] * RAD), theta_max=f(wing["pitch_max"] * RAD),
            theta_offset=f(wing["pitch_offset"] * RAD), kp_phi=f(wing["kp_roll"]),
            kd_p=f(wing["kd_roll"]), kp_theta=f(wing["kp_pitch"]), ki_theta=f(wing["ki_pitch"]),
            kd_q=f(wing["kd_pitch"]), k_yaw_damp=f(wing["k_yaw_damp"]), steer_max_frac=f(1.0),
        ),
        speeds=f(speeds),
    )  # fmt: skip
    turning = None
    if nt:
        gain, pivot, axis = np.zeros((nm, nt)), np.zeros((nm, 3)), np.zeros((nm, 3))
        axis[:, 1] = 1.0
        for i, p in enumerate(ms):
            if mount := hover.mount_of(spec, p):
                gain[i, servos.index(hover.leader(spec, mount))] = 1.0
                pivot[i] = np.array(mount.pos) - m.center
                axis[i] = np.array(mount.turns) / np.linalg.norm(mount.turns)
        turning = Tilts(f(pivot), f(axis), f(gain), f(t["hover"]), f(t["wing"]))
    deg = lambda x: np.asarray(x, float) * RAD
    return Airframe(
        mass=f(m.mass), inertia=f(m.inertia),
        aero=sweep_aero(aero, spec, m.center) if glides else body_aero(spec, mesh, aero, m.center),
        prop=prop,
        act_tau=f([*(s.lag for s in surf), *(p.lag for p in servos), *[ESC_LAG] * nm]),
        act_rate=f([*deg([s.speed for s in surf]), *deg([p.speed for p in servos]), *[1e3] * nm]),
        act_min=f([*deg([-s.up for s in surf]), *t["low"], *[0.0] * nm]),
        act_max=f([*deg([s.down for s in surf]), *t["high"], *[1.0] * nm]),
        contacts=c, law=law,
        rotor_drag=f([4e-5 * (d / 0.127) ** 3 for d in np.array(prop.D)]),
        lift=f(lift), forward=f(ahead), top=f(np.maximum(h["top"], 1e-6)), alloc=f(h["alloc"]),
        motor_tau=f(h["lag"]), tilts=turning, name=spec.name, hovers=hovers, glides=glides,
        n_tilt=nt,
    ), crash  # fmt: skip


def hover_contacts(spec: Spec, mesh: Mesh | None, m: masses.MassItem):
    """Contact parameters and crash limits of an aircraft that only hovers."""
    points = hover_points(spec, mesh)
    r = arm(spec)
    c = make_contacts(
        [p - m.center for _, _, p in points], m.mass, static_deflection=max(0.03 * r, 0.002),
        zeta=0.9, load_share=[2.0 / len(points)] * len(points), mu_roll=0.6, mu_lat=0.6,
    )  # fmt: skip
    names, kinds, _ = zip(*points, strict=True)
    return c, CrashLimits(names, tuple(k == "belly" for k in kinds), 3.0, 1.5, 36.0)


def hover_points(spec: Spec, mesh: Mesh | None):
    """A landing foot below every lifting motor, and points on top."""
    pos = np.array([p.pos for p in engines(spec)])[hover.lifting(spec)]
    mid = pos.mean(0)
    names, taken = [], set()
    for i, p in enumerate(pos):
        x, y = p[:2] - mid[:2]
        name = f"{'front' if x > 0 else 'rear'}-{'right' if y > 0 else 'left'}"
        names.append(name if name not in taken and len(pos) == 4 else f"motor {i + 1}")
        taken.add(name)
    out, tops = [], []
    if mesh is not None and len(mesh):
        feet = [i for i, b in enumerate(spec.bodies) if b.role in ("wheel", "skid")]
        v = np.concatenate([mesh.body(i)[0] for i in feet]) if feet else mesh.verts
        turn = lambda q: np.arctan2(q[:, 1] - mid[1], q[:, 0] - mid[0])
        off = np.abs((turn(v)[:, None] - turn(pos) + np.pi) % (2 * np.pi) - np.pi)
        near = np.argmin(off, 1)
        for i, name in enumerate(names):
            p = _lowest(v, near == i)
            out.append((f"{name} foot", "belly", p if p is not None else pos[i]))
        z = max(p[2][2] for p in out)
        out = [(n, k, np.array([p[0], p[1], z])) for n, k, p in out]
        top = mesh.verts[:, 2].min()
    else:
        far = np.linalg.norm(pos[0, :2] - mid[:2])
        out = [(f"{n} foot", "belly", q + [0, 0, 0.28 * far])
               for n, q in zip(names, pos, strict=True)]  # fmt: skip
        top = mid[2] - 0.28 * far
    for name, p in zip(names, pos, strict=True):
        x, y = mid[:2] + 0.45 * (p[:2] - mid[:2])
        tops.append((f"top ({name})", "structure", np.array([x, y, top])))
    return out + tops


# --------------------------------------------------------------------------------- entry
def visual(spec: Spec, mesh: Mesh | None, cg: np.ndarray) -> dict:
    """What the viewer needs to draw it (``models.js``, type ``mesh``)."""
    real = [p for p in spec.parts if p.kind != "chase"]
    v = mesh.verts if mesh is not None else np.array([p.pos for p in real])
    size = np.ptp(v, axis=0)
    motors_, servos = engines(spec), hover.servos(spec)
    ids, t = [p.id for p in servos], hover.tilts(spec)
    out = {
        "type": "mesh" if mesh is not None else "multirotor",
        "kind": spec.kind,
        "hovers": spec.hovers, "glides": spec.glides,
        "name": spec.name,
        "version": mesh_version(spec.name) if mesh is not None else "",
        "cut": cut_version(spec, mesh),
        "color": spec.color,
        "cg": [round(float(x), 5) for x in cg],
        "span": float(size[1]),
        "length": float(size[0]),
        "height": float(size[2]),
        "surfaces": [
            {"id": s.id, "body": s.body,
             "wing": host(spec, mesh, s) if s.body is None and mesh else None,
             "a": s.hinge[0], "b": s.hinge[1], "axis": hinge_axis(*np.array(s.hinge)).tolist()}
            for s in spec.surfaces
        ],
        "props": [
            {"pos": p.hub().round(5).tolist(), "axis": p.axis.round(6).tolist(),
             "diameter": p.propeller.diameter, "motor": i, "mount": p.mount}
            for i, p in enumerate(motors_) if p.propeller
        ],
        "mounts": [  # what turns: bodies and motors with their propellers
            {"id": p.id, "servo": ids.index(hover.leader(spec, p).id), "pivot": p.pos,
             "axis": p.turns, "rest": float(t["hover" if spec.hovers else "wing"][
                 ids.index(hover.leader(spec, p).id)]),
             "bodies": [i for i, b in enumerate(spec.bodies) if b.mount == p.id]}
            for p in spec.of("tilt")
        ],
    }  # fmt: skip
    # With the shape that the wind tunnel gets; without what the skin hides at any angle, and
    # without weights that are switched out of the airflow: those stand for the whole structure.
    share = airflow.shares(spec, mesh)
    seen = lambda p: (
        (share.get(p.id, 0) > 0 or p.mount is not None)
        and not (p.kind == "ballast" and p.airflow is False)
    )
    out["parts"] = [
        p.model_dump(include={"kind", "pos", "size", "rot", "tilt", "toe", "turns", "color",
                              "mount"})
        for p in spec.parts if p.kind != "light" and seen(p)
    ]  # fmt: skip
    out["lights"] = [
        {"pos": p.pos, "rot": p.rot, "size": p.size, "color": p.color or "#ffffff"}
        for p in spec.of("light")
    ]
    for key, kind in (("fpv", "camera"), ("chase", "chase")):  # where the views look from
        for p in spec.of(kind)[:1]:
            aim = bool(p.data.get("aim", 0))  # always at the aircraft
            out.setdefault("cameras", {})[key] = {
                "pos": p.pos, "rot": p.rot, "fov": p.data.get("fov", 60.0), "aim": aim
            }  # fmt: skip
    if spec.hovers:
        lifting = [p for p, x in zip(motors_, hover.lifting(spec), strict=True) if x]
        out["arm"] = arm(spec)
        out["rotor_diameter"] = max(
            (p.propeller.diameter for p in lifting if p.propeller), default=arm(spec)
        )
        if not spec.glides:
            out["span"] = max(out["span"], 2 * out["arm"])
    return out


def mesh_version(name: str) -> str:
    st = (store.folder(name) / "mesh.npz").stat()
    return hashlib.sha1(f"{st.st_mtime_ns}{st.st_size}".encode()).hexdigest()[:10]


def cut_version(spec: Spec, mesh: Mesh | None) -> str:
    """Changes when the control surfaces drawn on wings have to be cut out anew; "" if there are
    none."""
    if mesh is None or all(s.body is not None for s in spec.surfaces):
        return ""
    from .estimate import fingerprint

    return fingerprint(spec, mesh, solids=True, parts=False).replace(".", "")


def table(spec: Spec) -> dict | None:
    """The aerodynamics the user has chosen; the estimate if there is no tunnel result."""
    aero = expected(spec)
    if spec.fly_as == "expected" or aero is None or "static" not in aero:
        return aero
    limit = ranges.limits(spec.name, aero, spec.laminar)
    return ranges.changed(aero, limit, ranges.FLY[spec.fly_as])


def known_aero(spec: Spec, source: str) -> dict | None:
    """What was computed for the aircraft, if it is of use for what it is now: for one without a
    wing only the drag was computed, and that is no help once a body is marked as wing."""
    aero = store.load_aero(spec.name, source)
    return None if aero and spec.glides and "static" not in aero else aero


def expected(spec: Spec) -> dict | None:
    aero = known_aero(spec, spec.aero) or known_aero(spec, "estimate")
    return with_laminar(aero) if spec.laminar and aero is not None else aero


def with_laminar(aero: dict) -> dict:
    """Wind tunnel: its boundary layer is turbulent everywhere. Add what the sections' laminar part
    changes in the drag (``estimate.laminar_change``). The estimate has it already."""
    if aero["source"] != "tunnel" or "laminar" not in aero:
        return aero
    k = np.array(aero["static"])
    k[:, :, 0] += np.array(aero["laminar"])[:, None]
    return aero | {"static": k.tolist()}


def flight_speeds(spec: Spec, mass: float, aero: dict) -> dict:
    s = aero["reference"]["S"]
    stall = math.sqrt(2 * mass * G0 / (RHO * s * max(row[2] for row in _straight(aero))))
    cruise = spec.cruise_speed or max(math.sqrt(2 * mass * G0 / (RHO * s * 0.4)), 1.3 * stall)
    return {"stall": stall, "cruise": cruise, "launch": min(1.35 * stall, cruise)}


def trim_speed(spec: Spec, cruise: float) -> float:
    return spec.control.trim_speed or cruise


def make(spec: Spec, with_battery: bool = True) -> tuple[Airframe, CrashLimits]:
    return airframe(spec, store.load_mesh(spec.name), table(spec), with_battery)


def with_setup(v: Airframe, spec: Spec, ident: str | None = None) -> Airframe:
    """The aircraft with one of its control setups, None: the default one."""
    book = setups.of(spec.name) if store.original(spec.name) else setups.of_spec(spec)
    setup = book.get(ident) if ident else book.first
    return dataclasses.replace(v, law=setups.law(book, setup, v, setups.outputs(spec)))


_ONLY_SHOWN = {"setups", "setup", "title", "description", "type", "figures"}


def same_aircraft(name: str) -> str:
    """Changes with everything but the control setups and what is only shown: that needs no new
    build."""
    spec = store.load(name).model_dump(exclude=_ONLY_SHOWN)
    files = [x for x in store.version(name)[1:]]
    return hashlib.sha1(repr((sorted(spec.items()), files)).encode()).hexdigest()


@lru_cache(maxsize=48)
def _parts(name: str, same: str):
    """What takes long about an aircraft, kept while only its control setups change."""
    spec, mesh = store.load(name), store.load_mesh(name)
    vehicle, crash = make(spec)
    m, aero = total_mass(spec, mesh), table(spec)
    return (m, aero, vehicle, crash, visual(spec, mesh, m.center), endurance(spec, m, aero),
            setups.outputs(spec))  # fmt: skip


def entry(name: str) -> AircraftEntry:
    """Entry of an aircraft. Raises ``BuildError`` if it can't fly yet."""
    same = same_aircraft(name)
    spec = store.load(name)
    m, aero, vehicle, crash, looks, minutes, outputs = _parts(name, same)
    common = dict(
        name=name, title=spec.title, kind=spec.kind, crash=crash, visual=looks,
        build=lambda battery=True: with_setup(vehicle if battery else make(spec, False)[0], spec),
        description=spec.description or "Your own aircraft.",
        extra={
            "base": vehicle,
            "own_zero": spec.control.trim == "own",
            "endurance": minutes,
            "hovers": spec.hovers,
            "glides": spec.glides,
            "outputs": outputs,
            "thrust": full_throttle(spec, charge=1.0).get("thrust"),
            "type": spec.type,
            "figures": spec.figures,
            "same": same,
        },
    )  # fmt: skip
    wheels = any(b.role == "wheel" for b in spec.bodies)
    if not spec.glides:
        return AircraftEntry(
            **common, spawn_altitude=10.0, physics_hz=480.0, spawns=("air", "ground")
        )
    v = flight_speeds(spec, m.mass, aero)
    if spec.hovers:  # in the air it starts in hover
        return AircraftEntry(
            **common, cruise_speed=v["cruise"], spawn_altitude=20.0, physics_hz=480.0,
            spawns=("air", "ground"), trim_speed=trim_speed(spec, v["cruise"]),
        )  # fmt: skip
    return AircraftEntry(
        **common, cruise_speed=v["cruise"], spawn_altitude=60.0 if m.mass < 5 else 150.0,
        physics_hz=240.0 if m.mass > 0.3 else 480.0,
        spawns=("air", "runway") if wheels else ("air", "launch", "ground"),
        launch_speed=v["launch"], trim_speed=trim_speed(spec, v["cruise"]),
    )  # fmt: skip


def endurance(spec: Spec, m: masses.MassItem, aero: dict | None) -> float | None:
    """Minutes of cruise or, without a wing, of hover until 20 % charge are left."""
    b = battery(spec)
    try:
        if b is None or spec.of("thruster"):
            return None
        if not spec.glides:
            which = hover.lifting(spec)
            _, axis = hover.at_angles(spec, hover.tilts(spec)["hover"])
            need, speed = m.mass * G0 / float(-axis[which, 2].mean()), 0.0
        else:
            if aero is None:
                return None
            which = hover.forward(spec) if spec.hovers else None
            speed = flight_speeds(spec, m.mass, aero)["cruise"]
            lf = level_flight(spec, aero, m, speed)
            if lf is None:
                return None
            need = lf["drag"]
        thrust = lambda u: full_throttle(spec, u, speed, which=which)
        lo, hi = 0.0, 1.0
        for _ in range(12):
            u = 0.5 * (lo + hi)
            lo, hi = (u, hi) if thrust(u)["thrust"] < need else (lo, u)
        amps = thrust(hi)["current"]
        return float(0.8 * b.capacity * 60 / amps) if hi < 0.995 else None
    except (BuildError, KeyError):
        return None


# --------------------------------------------------------------------------------- checks
def report(spec: Spec, mesh: Mesh | None) -> dict:
    """Everything the editor shows about the whole aircraft. ``problems`` prevent flying,
    ``warnings`` don't."""
    problems, warnings, out = [], [], {}
    aero = table(spec)
    out["hovers"], out["glides"] = spec.hovers, spec.glides
    if not spec.hovers and mesh is None:
        problems.append("Import a model, or add motors that point up for an aircraft that hovers.")
    elif not spec.hovers and not spec.glides:
        problems.append(
            f"Mark at least one body as wing. (Without a wing it has to hover, but "
            f"{hover.why_not(spec)}.)"
        )
    items = []
    try:
        items = mass_items(spec, mesh)
        m = masses.total([i for _, i in items])
        out["mass"], out["cg"] = m.mass, m.center.tolist()
        out["inertia"] = m.inertia.tolist()
    except ValueError:
        problems.append("Give the bodies and parts their weights.")
        m = None
    if mesh is not None:
        bare = [b.name for b in spec.bodies if b.weighs and b.mass == 0 and b.role != "pin"]
        if bare:
            some = ", ".join(bare[:3]) + (f" and {len(bare) - 3} more" if len(bare) > 3 else "")
            warnings.append(f"No weight entered: {some}.")
    try:
        full, simple = full_throttle(spec), spec.of("thruster")
        if not engines(spec):
            problems.append("Add a motor with a propeller, or a simple thrust unit.")
        if not spec.of("battery") and not simple:
            problems.append("Add a battery.")
        if full:
            out["power"] = {k: v for k, v in full.items() if k not in ("speeds", "each")}
            share = full["thrust"] / (m.mass * G0) if m else 1.0
        if full and not simple:
            b = spec.of("battery")[0].data
            limit, amps = b.get("c_rating", 0) * b["capacity"], full["current"]
            if limit and amps > limit:
                warnings.append(
                    f"Full throttle draws {amps:.0f} A, the battery is rated for {limit:.0f} A."
                )
            if min(x["I_max"] for x in motors(spec)) * 0.98 < full["motor_current"]:
                warnings.append("At full throttle the ESC or the motor reaches its current limit.")
        if full and share < 1 / 3:
            warnings.append(f"Thrust is only {share:.0%} of the weight: hard to take off.")
    except (BuildError, KeyError) as e:
        problems.append(f"{str(e)[:1].upper()}{str(e)[1:]}.")
    if spec.glides and spec.hovers and not hover.forward(spec).any():
        problems.append(f"{NO_WAY_AHEAD[:1].upper()}{NO_WAY_AHEAD[1:]}.")
    elif spec.glides and mesh is not None:
        _check_wing(spec, mesh, aero, m, problems, warnings, out)
    if not problems:
        try:
            make(spec)
        except (BuildError, ValueError) as e:
            problems.append(f"{str(e)[:1].upper()}{str(e)[1:]}.")
    if m and not problems:
        out["endurance"] = endurance(spec, m, aero)
        if spec.hovers:
            v = with_setup(make(spec)[0], spec)
            out["hover_throttle"] = float(v.hover_throttle())
            out["motor_lag"] = float(v.motor_tau)
            if out["hover_throttle"] > 0.6:
                warnings.append(
                    f"It hovers at {out['hover_throttle']:.0%} throttle: little is left to steer."
                )
            _check_controller(spec, v, warnings)
    return {"problems": problems, "warnings": warnings, "ready": not problems, **out}


def _check_controller(spec, v, warnings):
    from .controllers import exists

    for s in spec.setups:
        if s.kind != "code" and s.controller and not exists(s.controller):
            warnings.append(f"{s.title}: its controller is missing, the built-in one flies.")
    k = v.law.hover  # damping of a rate loop with P, D and the motor lag alone
    damping = (1 + k.kd[0]) / (2 * jnp.sqrt(jnp.maximum(k.kp[0], 1e-6) * v.motor_tau))
    if damping < 0.45:
        warnings.append(
            f"Its motors are slow for this flight controller ({1000 * float(v.motor_tau):.0f} ms): "
            "it will swing. The designer in the step Controls can suggest values that fit."
        )


def _check_wing(spec, mesh, aero, m, problems, warnings, out):
    from .estimate import outdated

    shares = {k: sum(getattr(s, k) for s in spec.surfaces) for k in ("roll", "pitch", "yaw")}
    if not spec.surfaces:
        (warnings if spec.hovers else problems).append("Add control surfaces.")
    else:
        for k, text in (("roll", "roll"), ("pitch", "pitch")):
            if not shares[k]:
                warnings.append(f"No control surface has a share of {text}.")
    if aero is None:
        problems.append("Compute the aerodynamics (step 5).")
        return
    out["aero_source"] = aero["source"]
    out["aero_outdated"] = outdated(aero, spec, mesh)
    if out["aero_outdated"]:
        warnings.append("Shape or control surfaces have changed: compute the aerodynamics again.")
    warnings += aero.get("notes", [])
    if m is None or any(s.id not in aero["surfaces"] for s in spec.surfaces):
        return
    lon = longitudinal(aero, m.center)
    out["margin"], out["x_np"] = lon["margin"], lon["x_np"]
    out["speeds"] = flight_speeds(spec, m.mass, aero)
    if lon["margin"] < 0.03:
        where, will = ("behind", "will not") if lon["margin"] < 0 else ("close to", "will hardly")
        warnings.append(
            f"The centre of gravity is {where} the neutral point: the aircraft {will} hold its "
            "attitude. Move weight forward."
        )
    elif lon["margin"] > 0.25:
        warnings.append("Very nose-heavy: it will need a lot of elevator. Move weight back.")
    if spec.surfaces and shares["pitch"]:
        lf = level_flight(spec, aero, m, out["speeds"]["cruise"])
        if lf is None:
            warnings.append(
                f"It can't be trimmed at {out['speeds']['cruise']:.0f} m/s: check the centre of "
                "gravity, the elevator travel or the cruise speed."
            )
        else:
            out["trim"] = lf
        _check_zero(spec, aero, m, warnings, out)
    _spread(spec, m, out)


def _spread(spec, m, out):
    """How uncertain stall and glide are (``ranges``). Flown as one end, the range stays."""
    aero = expected(spec)
    limit = ranges.limits(spec.name, aero, spec.laminar)
    out["ranges"] = limit | {"stall": [], "glide": []}
    cruise = out["speeds"]["cruise"]
    for where in (-1.0, 1.0):
        end = ranges.changed(aero, limit, where)
        out["ranges"]["stall"].append(flight_speeds(spec, m.mass, end)["stall"])
        lf = level_flight(spec, end, m, cruise) if "trim" in out else None
        out["ranges"]["glide"].append(lf and float(m.mass * G0 / lf["drag"]))


def _check_zero(spec, aero, m, warnings, out):
    """The zero-points that level flight at the trim speed needs, and with own ones the speed they
    belong to."""
    v = out["speeds"]
    speed = trim_speed(spec, v["cruise"])
    out["zero"] = {"speed": speed, "angles": None, "hands_off": None}
    lf = level_flight(spec, aero, m, speed)
    pitch = mixer(spec, m.center)[:, 1]
    if lf is not None:
        angles = [float(np.clip(k * lf["elevator"], -s.up, s.down))
                  for s, k in zip(spec.surfaces, pitch, strict=True)]  # fmt: skip
        ids = [s.id for s in spec.surfaces]
        out["zero"]["angles"] = dict(zip(ids, (round(a, 2) for a in angles), strict=True))
    if spec.control.trim == "own":
        now = float(pitch @ [s.neutral for s in spec.surfaces] / (pitch @ pitch))
        found = [(level_flight(spec, aero, m, x), x)
                 for x in np.linspace(1.05 * v["stall"], 3 * v["cruise"], 24)]  # fmt: skip
        found = [(r["elevator"], x) for r, x in found if r is not None]
        for (e0, x0), (e1, x1) in zip(found[:-1], found[1:], strict=True):
            if e0 != e1 and min(e0, e1) <= now <= max(e0, e1):
                out["zero"]["hands_off"] = float(x0 + (now - e0) / (e1 - e0) * (x1 - x0))
                break
    elif lf is not None and abs(lf["elevator"]) > 0.5 * spec.control.pitch:
        warnings.append(
            f"To fly level at {speed:.0f} m/s the elevator stands {abs(lf['elevator']):.0f}° "
            f"{'up' if lf['elevator'] < 0 else 'down'} without any stick. Faster than that, the "
            f"nose {'rises' if lf['elevator'] < 0 else 'drops'} strongly. Another trim speed or "
            "centre of gravity helps (Control surfaces, Zero-points)."
        )
