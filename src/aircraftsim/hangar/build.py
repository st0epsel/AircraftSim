"""From an entered aircraft to a flying one: masses, drive, aerodynamics, contacts, checks."""

from __future__ import annotations

import dataclasses
import hashlib
import math

import jax.numpy as jnp
import numpy as np

from ..aircraft import AircraftEntry
from ..fdm.ground import MU_ROLL_GRASS, concat_contacts, make_contacts
from ..fdm.models.assembled import AssembledAircraft, PlateBody, SweepAero
from ..fdm.models.fixed_wing import FixedWing, FixedWingGains
from ..fdm.models.multirotor import Multirotor
from ..fdm.power import (
    LIPO_CHARGE,
    LIPO_VOLTS,
    Battery,
    ElectricDrive,
    LinearDrive,
    RotorSupply,
    motor_lag,
)
from ..sim.crash import CrashLimits
from . import airflow, ranges
from . import mass as masses
from . import spec as store
from .airflow import UP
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
            at = p.hub(thrust_axis(p, spec))
            out.append((p.propeller.name, masses.box(p.propeller.mass, at, (0.01, d / 2, d / 2))))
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


def thrust_axis(p: Part, spec: Spec | None = None) -> np.ndarray:
    """A quad's motors all point up."""
    return UP if spec is not None and spec.kind == "multirotor" else p.axis


def engines(spec: Spec) -> list[Part]:
    """Everything that pulls or pushes: motors, or simple thrust units instead."""
    ms, simple = spec.of("motor"), spec.of("thruster")
    if ms and simple:
        raise BuildError("use either motors or simple thrust units, not both")
    if simple and spec.kind == "multirotor":
        raise BuildError("a quad needs real motors, not simple thrust units")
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
        axis=f([thrust_axis(p) for p in parts]),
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


def full_throttle(spec: Spec, throttle: float = 1.0, speed: float = 0.0, charge=0.8) -> dict:
    """All motors together on the sagging battery."""
    if simple := engines(spec) if spec.of("thruster") else []:
        left = [max(1.0 - speed * thrust_fade(p), 0.0) for p in simple]
        a, b = (
            sum(p.data.get(k, d) * s for p, s in zip(simple, left, strict=True))
            for k, d in (("t0", 0.0), ("t1", 10.0))
        )
        return {"thrust": a + throttle * (b - a)}
    b, ms = battery(spec), motors(spec)
    if b is None or not ms:
        return {}
    v0 = float(b.cells) * float(np.interp(charge, LIPO_CHARGE, LIPO_VOLTS))
    v, r = v0, float(b.R)
    for _ in range(25):
        ops = [operating_point(m, v, throttle, speed) for m in ms]
        amps = sum(o["battery_current"] for o in ops) + aux_current(spec)
        v = 0.5 * v + 0.5 * max(v0 - r * amps, 0.5 * v0)
    return {
        "thrust": sum(o["thrust"] for o in ops), "current": amps, "voltage": v,
        "motor_current": max(o["current"] for o in ops), "rpm": ops[0]["speed"] * 30 / np.pi,
        "speeds": [o["speed"] for o in ops],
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
                ax = thrust_axis(m)
                r = pts - m.hub()
                back = -(r @ ax)
                off = np.linalg.norm(r + back[:, None] * ax, axis=1)
                out[i, j] = np.mean((back > 0) & (off < 0.42 * d))
    return out


def motor_moves(spec: Spec) -> list[dict]:
    """How each motor answers the sticks, for showing it: name of its place, sense of rotation
    about the thrust line, and whether roll right, pitch back and yaw right speed it up."""
    ms = spec.of("motor") or spec.of("thruster")
    if spec.kind == "multirotor":
        try:
            ms = quad_motors(spec)
        except BuildError:
            return []
        mid = np.mean([m.pos for m in ms], axis=0)
        out = []
        for m, spin in zip(ms, QUAD_SPIN, strict=True):
            x, y = np.sign(np.array(m.pos) - mid)[:2]
            name = f"{'front' if x > 0 else 'rear'} {'right' if y > 0 else 'left'}"
            out.append({"id": m.id, "name": name, "turn": spin, "mix": [float(-y), float(x), spin]})
        return out
    side = lambda y: "" if abs(y) < 0.01 or len(ms) == 1 else " right" if y > 0 else " left"
    return [
        {"id": m.id, "name": f"Motor{side(m.pos[1])}", "turn": -1.0 if m.reverse else 1.0,
         "mix": [0.0, 0.0, 0.0]}
        for m in ms
    ]  # fmt: skip


# -------------------------------------------------------------------------- aerodynamics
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
    """Nose-up moment per newton of thrust shared by all motors [m]."""
    ms = spec.of("motor") or spec.of("thruster")
    return sum(np.cross(p.hub() - cg, thrust_axis(p))[1] for p in ms) / max(len(ms), 1)


# ------------------------------------------------------------------------------- contacts
def _lowest(v: np.ndarray, keep: np.ndarray) -> np.ndarray | None:
    return v[keep][np.argmax(v[keep][:, 2])] if keep.any() else None


def contact_points(spec: Spec, mesh: Mesh) -> list[tuple[str, str, np.ndarray]]:
    """(name, "wheel" | "belly" | "structure", point) in editor axes."""
    v = mesh.verts
    lo, hi = v.min(0), v.max(0)
    half = max(hi[1], -lo[1])
    out = []
    gear = [i for i, b in enumerate(spec.bodies) if b.role in ("wheel", "skid")]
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
        gear += [kind == "wheel" or (kind == "belly" and not wheels)] * len(ps)
    crash = CrashLimits(tuple(names), tuple(gear), 2.5 if wheels else 2.0, 1.5, 14.0)
    return concat_contacts(*groups), crash


# ------------------------------------------------------------------------------- vehicles
def fixed_wing(spec: Spec, mesh: Mesh, aero: dict, with_battery: bool = True):
    m = total_mass(spec, mesh)
    k = spec.control
    c, crash = contacts(contact_points(spec, mesh), spec, m, aero["reference"]["b"])
    surf = spec.surfaces
    if not surf:
        raise BuildError("the aircraft has no control surface")
    vehicle = AssembledAircraft(
        mass=f(m.mass), inertia=f(m.inertia), aero=sweep_aero(aero, spec, m.center),
        prop=drive(spec, m.center, with_battery),
        act_tau=f([s.lag for s in surf]), act_rate=f([s.speed * RAD for s in surf]),
        act_min=f([-s.up * RAD for s in surf]), act_max=f([s.down * RAD for s in surf]),
        contacts=c,
        gains=FixedWingGains(
            da_max=f(max(k.roll, 0.1) * RAD), de_max=f(max(k.pitch, 0.1) * RAD),
            dr_max=f(max(k.yaw, 0.1) * RAD), flap_max=f(k.flap * RAD),
            phi_max=f(k.bank_max * RAD), theta_max=f(k.pitch_max * RAD),
            theta_offset=f(k.pitch_offset * RAD), kp_phi=f(k.kp_roll), kd_p=f(k.kd_roll),
            kp_theta=f(k.kp_pitch), ki_theta=f(k.ki_pitch), kd_q=f(k.kd_pitch),
            k_yaw_damp=f(k.k_yaw_damp), steer_max_frac=f(1.0),
        ),
        prop_axis_offset=f([0, 0, 0]), prop_spin=f(1.0), name=spec.name,
        surface_mix=f(mixer(spec, m.center)),
        surface_zero=f([s.neutral * RAD for s in surf]) if k.trim == "own" else None,
    )  # fmt: skip
    return vehicle, crash


#: Rotor order and spin of the built-in quads: front right, rear right, rear left, front left.
QUAD_SPIN = (1.0, -1.0, 1.0, -1.0)


def quad_motors(spec: Spec) -> list[Part]:
    """The four motors in the order the controller expects."""
    ms = spec.of("motor")
    if len(ms) != 4:
        raise BuildError(f"a quad needs four motors, this one has {len(ms)}")
    p = np.array([m.pos for m in ms])
    r = p - p.mean(0)
    corner = {(True, True): 0, (False, True): 1, (False, False): 2, (True, False): 3}
    where = [corner[bool(x > 0), bool(y > 0)] for x, y, _ in r]
    if sorted(where) != [0, 1, 2, 3]:
        raise BuildError("place one motor in each corner: front and rear, left and right")
    if np.ptp(p[:, 2]) > 0.3 * np.ptp(p[:, 0]):
        raise BuildError("the motors have to be at about the same height")
    return [ms[where.index(i)] for i in range(4)]


def drag_areas(spec: Spec, mesh: Mesh | None, aero: dict | None) -> np.ndarray:
    """Drag coefficient times area seen from the front, the side and the top [m^2]."""
    if aero and "drag_area" in aero:
        return np.array(aero["drag_area"])
    ms = np.array([m.pos for m in quad_motors(spec)])
    if mesh is None or not len(mesh):
        arm = np.linalg.norm(ms[:, :2] - ms[:, :2].mean(0), axis=1).mean()
        return np.array([0.012, 0.012, 0.025]) * (arm / 0.125) ** 2
    tri = airflow.triangles(spec, mesh)
    if not len(tri):
        raise BuildError("nothing is in the airflow")
    return silhouettes(tri, 100)[0] * np.array([1.0, 1.0, 1.1])


def quad(spec: Spec, mesh: Mesh | None, aero: dict | None, with_battery: bool = True):
    from .controllers import gains_for

    order = quad_motors(spec)
    by_part = dict(zip([p.id for p in spec.of("motor")], motors(spec), strict=True))
    ms = [by_part[p.id] for p in order]
    first = ms[0]
    if any(abs(x["D"] - first["D"]) > 1e-6 or abs(x["K"] - first["K"]) > 1e-9 for x in ms):
        raise BuildError("all four motors and propellers have to be the same")
    batt = battery(spec)
    if batt is None:
        raise BuildError("the quad has no battery")
    m = total_mass(spec, mesh)
    k_t = float(first["CT"][0]) * RHO * first["D"] ** 4 / (4 * np.pi**2)
    k_q = float(first["CQ"][0]) * RHO * first["D"] ** 5 / (4 * np.pi**2)
    top = full_throttle(spec, charge=1.0)
    w_max = float(np.mean(top["speeds"]))
    hover = math.sqrt(m.mass * G0 / 4 / k_t)
    if hover > 0.95 * w_max:
        raise BuildError("too heavy: the motors can't lift it")
    arm = float(np.mean([np.linalg.norm((np.array(p.pos) - m.center)[:2]) for p in order]))
    scale = first["D"] / 0.127  # against the built-in 5-inch quad
    pos = [np.array(p.pos) - m.center for p in order]
    supply = RotorSupply(
        battery=batt, K=f(first["K"]), R=f(first["R"]), i0=f(first["i0"]),
        I_max=f(first["I_max"]), I_aux=f(aux_current(spec)),
    )  # fmt: skip
    points = quad_points(spec, mesh, order)
    c = make_contacts(
        [p - m.center for _, _, p in points], m.mass, static_deflection=max(0.03 * arm, 0.002),
        zeta=0.9, load_share=[0.25] * len(points), mu_roll=0.6, mu_lat=0.6,
    )  # fmt: skip
    names, kinds, _ = zip(*points, strict=True)
    crash = CrashLimits(names, tuple(k == "belly" for k in kinds), 3.0, 1.5, 36.0)
    gains, lock = gains_for(spec.controller, m.inertia, 4 * k_t * w_max**2)
    lag = motor_lag(first["K"], first["R"], first["J"], k_q, hover) + 0.005  # + the ESC's delay
    return Multirotor(
        mass=f(m.mass), inertia=f(m.inertia), rotor_pos=f([[*p[:2], 0.0] for p in pos]),
        rotor_spin=f(QUAD_SPIN), k_thrust=f(k_t), k_torque=f(k_q), w_max=f(w_max),
        motor_tau=f(lag), rotor_inertia=f(first["J"]), k_rotor_drag=f(4e-5 * scale**3),
        cd_area=f(drag_areas(spec, mesh, aero)), rot_damping=f([2e-4 * (arm / 0.125) ** 4] * 3),
        contacts=c, gains=gains, name=spec.name, mode_lock=lock,
        supply=supply if with_battery else None,
    ), crash  # fmt: skip


def quad_points(spec: Spec, mesh: Mesh | None, order: list[Part]):
    """Landing feet below the four corners, and points on top."""
    corners = ("front-right", "rear-right", "rear-left", "front-left")
    pos = np.array([p.pos for p in order])
    mid = pos.mean(0)
    out, tops = [], []
    if mesh is not None and len(mesh):
        v = mesh.verts
        for i, name in enumerate(corners):
            s = np.sign(pos[i, :2] - mid[:2])
            p = _lowest(v, np.all((v[:, :2] - mid[:2]) * s > 0, axis=1))
            out.append((f"{name} foot", "belly", p if p is not None else pos[i]))
        z = max(p[2][2] for p in out)
        out = [(n, k, np.array([p[0], p[1], z])) for n, k, p in out]
        top = v[:, 2].min()
    else:
        arm = np.linalg.norm(pos[0, :2] - mid[:2])
        out = [
            (f"{n} foot", "belly", q + [0, 0, 0.28 * arm])
            for n, q in zip(corners, pos, strict=True)
        ]
        top = mid[2] - 0.28 * arm
    for i, name in enumerate(corners):
        x, y = mid[:2] + 0.45 * (pos[i, :2] - mid[:2])
        tops.append((f"top ({name})", "structure", np.array([x, y, top])))
    return out + tops


# --------------------------------------------------------------------------------- entry
def visual(spec: Spec, mesh: Mesh | None, cg: np.ndarray) -> dict:
    """What the viewer needs to draw it (``models.js``, type ``mesh``)."""
    real = [p for p in spec.parts if p.kind != "chase"]
    v = mesh.verts if mesh is not None else np.array([p.pos for p in real])
    size = np.ptp(v, axis=0)
    quad_ = spec.kind == "multirotor"
    motors_ = quad_motors(spec) if quad_ else spec.of("motor")
    out = {
        "type": "mesh" if mesh is not None else "multirotor",
        "kind": spec.kind,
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
            {"pos": p.hub(thrust_axis(p, spec)).round(5).tolist(),
             "axis": thrust_axis(p, spec).tolist(), "diameter": p.propeller.diameter}
            for p in motors_ if p.propeller
        ],
    }  # fmt: skip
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
    if quad_:
        pos = np.array([p.pos for p in motors_])
        out["arm"] = float(np.linalg.norm((pos - pos.mean(0))[:, :2], axis=1).mean())
        out["rotor_diameter"] = motors_[0].propeller.diameter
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

    return fingerprint(spec, mesh, solids=True).replace(".", "")


def table(spec: Spec) -> dict | None:
    """The aerodynamics the user has chosen; the estimate if there is no tunnel result."""
    aero = expected(spec)
    if spec.fly_as == "expected" or aero is None or "static" not in aero:
        return aero
    limit = ranges.limits(spec.name, aero, spec.laminar)
    return ranges.changed(aero, limit, ranges.FLY[spec.fly_as])


def expected(spec: Spec) -> dict | None:
    aero = store.load_aero(spec.name, spec.aero) or store.load_aero(spec.name, "estimate")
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


def make(spec: Spec, with_battery: bool = True) -> tuple[FixedWing | Multirotor, CrashLimits]:
    mesh, aero = store.load_mesh(spec.name), table(spec)
    if spec.kind == "multirotor":
        return quad(spec, mesh, aero, with_battery)
    if mesh is None:
        raise BuildError("import a model first")
    if aero is None:
        raise BuildError("the aerodynamics are missing: run the quick estimate")
    return fixed_wing(spec, mesh, aero, with_battery)


def entry(name: str) -> AircraftEntry:
    """Registry entry of an own aircraft. Raises ``BuildError`` if it can't fly yet."""
    spec, mesh = store.load(name), store.load_mesh(name)
    vehicle, crash = make(spec)
    m = total_mass(spec, mesh)
    common = dict(
        name=name, title=spec.title, kind=spec.kind, crash=crash,
        visual=visual(spec, mesh, m.center),
        build=lambda battery=True: _designed(spec, vehicle if battery else make(spec, False)[0]),
        description=spec.description or "Your own aircraft.",
        extra={
            "own": not store.shipped(name),
            "shipped": store.shipped(name),
            "endurance": endurance(spec, m, table(spec)),
        },
    )  # fmt: skip
    if spec.kind == "multirotor":
        return AircraftEntry(
            **common, spawn_altitude=10.0, physics_hz=480.0, spawns=("air", "ground")
        )
    v = flight_speeds(spec, m.mass, table(spec))
    wheels = any(b.role == "wheel" for b in spec.bodies)
    return AircraftEntry(
        **common, cruise_speed=v["cruise"], spawn_altitude=60.0 if m.mass < 5 else 150.0,
        physics_hz=240.0 if m.mass > 0.3 else 480.0,
        spawns=("air", "runway") if wheels else ("air", "launch", "ground"),
        launch_speed=v["launch"], trim_speed=trim_speed(spec, v["cruise"]),
    )  # fmt: skip


def _designed(spec: Spec, v):
    """A quad with its controller design as the file is now."""
    if spec.kind != "multirotor":
        return v
    from .controllers import gains_for

    g, lock = gains_for(spec.controller, v.gains.inertia_est, v.gains.thrust_max_est)
    return dataclasses.replace(v, gains=g, mode_lock=lock)


def endurance(spec: Spec, m: masses.MassItem, aero: dict | None) -> float | None:
    """Minutes of cruise or hover until 20 % charge are left."""
    b = battery(spec)
    try:
        if b is None or spec.of("thruster"):
            return None
        if spec.kind == "multirotor":
            need, speed = m.mass * G0, 0.0
        else:
            if aero is None:
                return None
            speed = flight_speeds(spec, m.mass, aero)["cruise"]
            lf = level_flight(spec, aero, m, speed)
            if lf is None:
                return None
            need = lf["drag"]
        lo, hi = 0.0, 1.0
        for _ in range(12):
            u = 0.5 * (lo + hi)
            lo, hi = (u, hi) if full_throttle(spec, u, speed)["thrust"] < need else (lo, u)
        amps = full_throttle(spec, hi, speed)["current"]
        return float(0.8 * b.capacity * 60 / amps) if hi < 0.995 else None
    except (BuildError, KeyError):
        return None


# --------------------------------------------------------------------------------- checks
def report(spec: Spec, mesh: Mesh | None) -> dict:
    """Everything the editor shows about the whole aircraft. ``problems`` prevent flying,
    ``warnings`` don't."""
    problems, warnings, out = [], [], {}
    aero = table(spec)
    if spec.kind == "fixed_wing" and mesh is None:
        problems.append("Import a model.")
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
            out["power"] = {k: v for k, v in full.items() if k != "speeds"}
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
    if spec.kind == "fixed_wing" and mesh is not None:
        _check_wing(spec, mesh, aero, m, problems, warnings, out)
    if not problems:
        try:
            make(spec)
        except (BuildError, ValueError) as e:
            problems.append(f"{str(e)[:1].upper()}{str(e)[1:]}.")
    if m and not problems:
        out["endurance"] = endurance(spec, m, aero)
        if spec.kind == "multirotor":
            v = make(spec)[0]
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

    if not exists(spec.controller):
        warnings.append("Its flight controller is missing: it flies with the built-in one.")
    k = v.gains  # damping of a rate loop with P, D and the motor lag alone
    damping = (1 + k.kd[0]) / (2 * jnp.sqrt(jnp.maximum(k.kp[0], 1e-6) * v.motor_tau))
    if damping < 0.45:
        warnings.append(
            f"Its motors are slow for this flight controller ({1000 * float(v.motor_tau):.0f} ms): "
            "it will swing. The controller designer can suggest values that fit."
        )


def _check_wing(spec, mesh, aero, m, problems, warnings, out):
    from .estimate import fingerprint

    if not any(b.role == "wing" for b in spec.bodies):
        problems.append("Mark at least one body as wing.")
    shares = {k: sum(getattr(s, k) for s in spec.surfaces) for k in ("roll", "pitch", "yaw")}
    if not spec.surfaces:
        problems.append("Add control surfaces.")
    else:
        for k, text in (("roll", "roll"), ("pitch", "pitch")):
            if not shares[k]:
                warnings.append(f"No control surface has a share of {text}.")
    if aero is None:
        problems.append("Compute the aerodynamics (step 5).")
        return
    out["aero_source"] = aero["source"]
    tunnel = aero.get("source") == "tunnel"
    out["aero_outdated"] = aero["fingerprint"] != fingerprint(spec, mesh, solids=tunnel)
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
