"""Write the aircraft that exist in Python (``aircraft/*.py``) in the editor's format, in which all
aircraft fly: aircraft/shipped/<name>/. The ones in Python stay the reference.

    uv run python tools/make_editable.py [name ...]

* Weight, centre of gravity and moments of inertia are the original's: a block called "Structure
  and equipment" has what the drawn parts leave over.
* Aeroplanes get a simple model drawn to their dimensions. Their aerodynamics are the original's,
  sampled into tables at every angle. They don't follow from the model.
* The quads get a simple frame with a canopy. Their drag is the original's, too.
* What differs is compared at the end and lands in each SOURCES.md."""

from __future__ import annotations

import dataclasses
import json
import re
import sys
import tempfile
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from make_flying_wing_stl import geometry, loft, stl
from make_small_planes import body, both, camera, hinge_of, wheel, wing
from scipy.optimize import least_squares

from aircraftsim.aircraft import REGISTRY, flying_wing
from aircraftsim.fdm.models.jsbsim_aero import JSBSimAero
from aircraftsim.fdm.rigid_body import RigidBodyState
from aircraftsim.fdm.trim import trim_fixed_wing
from aircraftsim.fdm.types import Environment
from aircraftsim.fdm.vehicle import air_data
from aircraftsim.hangar import airflow, build, controllers, estimate, importer, setups, spec
from aircraftsim.hangar import mass as masses
from aircraftsim.hangar.stl import assemble

OUT = Path(__file__).parents[1] / "src/aircraftsim/aircraft/shipped"
DEG = np.pi / 180


# ------------------------------------------------------------------- weight and inertia
def rest_block(have, mass, center, inertia) -> dict:
    """The block that is missing to a total weight, centre of gravity and inertia (about it)."""
    m = mass - have.mass
    if m <= 0:
        raise ValueError(f"{-m:.3f} kg too heavy")
    at = (mass * center - have.mass * have.center) / m
    shift = lambda k, r: k * (r @ r * np.eye(3) - np.outer(r, r))
    j = inertia - have.inertia - shift(have.mass, have.center - center) - shift(m, at - center)
    values, axes = np.linalg.eigh(j)
    order = [int(np.argmax(np.abs(axes[i]))) for i in range(3)]  # nearest to x, y, z
    if sorted(order) != [0, 1, 2]:
        order = [0, 1, 2]
    values, axes = values[order], axes[:, order]
    axes = axes * np.sign(np.diag(axes))
    sides = 6 * (values.sum() - 2 * values) / m
    if min(sides) <= 0:
        raise ValueError(f"no block has this inertia: {j}")
    # rotation = yaw * pitch * roll, as in ``Part.turned``
    rot = (np.arctan2(axes[2, 1], axes[2, 2]), -np.arcsin(axes[2, 0]),
           np.arctan2(axes[1, 0], axes[0, 0]))  # fmt: skip
    r = lambda v: tuple(round(float(x), 5) for x in v)
    return dict(mass=round(float(m), 5), pos=r(at), size=r(np.sqrt(sides)), rot=r(np.degrees(rot)))


def control_setups(hovers: bool, values: dict) -> list:
    out = setups.usual(hovers)
    out[0].values = {k: x for k, x in values.items() if x != setups.WING[k][2]}
    return out


def with_rest(s, mesh, mass, center, inertia):
    k = rest_block(build.total_mass(s, mesh), mass, np.asarray(center), np.asarray(inertia))
    # As large as the inertia asks for, so it reaches through the skin: no thing the air could hit.
    part = spec.Part(id="rest", kind="ballast", airflow=False, name="Structure and equipment",
                     source="what is"
                     " missing to weight, balance and inertia of the original", **k)  # fmt: skip
    return s.model_copy(update={"parts": [*s.parts, part]})


def heavier(s, mesh, mass, center, inertia, load):
    """The weight that is missing goes into the bodies: exactly the original's total, its centre of
    gravity as well as possible, and an inertia that is similar. Wheels stay as they are.
    ``load`` = (name, size, (x from, x to), (z from, z to)): what it carries."""
    full = build.mass_items(s, mesh)
    n, fixed = len(s.bodies), [m for _, m in full]
    groups = {}  # a wing and its control surfaces alike, and so left and right
    host = {x.body: x.wing for x in s.surfaces}
    for i, b in enumerate(s.bodies):
        if b.role != "wheel":
            of = s.bodies[host.get(i, i)].name
            groups.setdefault(re.sub(" (left|right)$", "", of), []).append(i)
    groups, size = list(groups.values()), np.sqrt(np.trace(inertia) / mass)

    name, box, *room = load
    sides = np.array(box) ** 2
    own = np.diag(sides.sum() - sides) / 12

    def off(x):
        at, m = np.array([x[-3], 0.0, x[-2]]), np.exp(x[-1])
        x = np.exp(x[:-3])
        items = [*fixed, masses.MassItem(m, at, m * own)]
        for k, g in zip(x, groups, strict=True):
            for i in g:
                m = fixed[i]
                items[i] = type(m)(m.mass * k, m.center, m.inertia * k)
        m = masses.total(items)
        j = np.diag(m.inertia) / np.diag(inertia) - 1
        off = (m.center - center)[[0, 2]] / size  # a little up or down matters less
        return np.r_[1e3 * (m.mass / mass - 1), off * [100, 10], j]

    low = [*[np.log(0.3)] * len(groups), room[0][0], room[1][0], np.log(0.01 * mass)]
    high = [*[np.log(40)] * len(groups), room[0][1], room[1][1], np.log(mass)]
    scale = [1.0] * len(groups) + [0.1, 0.1, 1.0]
    tries = [
        least_squares(off, [*[0.0] * len(groups), a, np.mean(room[1]), np.log(b * mass)],
                      bounds=(low, high), x_scale=scale)
        for a in np.linspace(*room[0], 5)[1:-1] for b in (0.1, 0.25, 0.45)
    ]  # fmt: skip
    x = min(tries, key=lambda t: t.cost).x
    k, m = np.exp(x[:-3]), np.exp(x[-1])
    bodies = list(s.bodies)
    for scale, g in zip(k, groups, strict=True):
        for i in g:
            bodies[i] = bodies[i].model_copy(
                update={"mass": round(bodies[i].mass * float(scale), 5)}
            )
    part = spec.Part(id="load", kind="ballast", name=name, mass=round(float(m), 5), size=box,
                     pos=(round(float(x[-3]), 4), 0.0, round(float(x[-2]), 4)),
                     source="chosen for weight and balance of the original")  # fmt: skip
    s = s.model_copy(update={"bodies": bodies, "parts": [*s.parts, part]})
    print("   sticks out:", {k: v for k, v in airflow.shares(s, mesh).items() if v}, part.pos)
    m = build.total_mass(s, mesh)
    print("   weights:", {b.name: b.mass for b in bodies[:n]})
    print(f"   centre of gravity off by {1000 * (m.center - center)} mm,"
          f" inertia {np.diag(m.inertia) / np.diag(inertia) - 1}")  # fmt: skip
    return s


# -------------------------------------------------------------------------- aerodynamics
def sampled(v, plain: dict, s, cg, speed: float, ways: dict) -> dict:
    """The original's aerodynamics as tables, about the centre of gravity ``cg``. ``ways``:
    surface id -> (which virtual surface of the original, share of its effect)."""
    a, env = v.aero, Environment.make()
    S, b, c = float(a.S), float(a.b), float(a.c)
    jsb = isinstance(a, JSBSimAero)

    def coeff(alpha, beta, omega, act, alpha_dot=0.0):
        ca, sa, cb = jnp.cos(alpha), jnp.sin(alpha), jnp.cos(beta)
        vel = speed * jnp.stack([ca * cb, jnp.sin(beta), sa * cb])
        rb = RigidBodyState(jnp.array([0.0, 0, -500]), vel, jnp.array([1.0, 0, 0, 0]), omega)
        ad, more = air_data(rb, env, jnp.zeros(3)), {}
        if jsb:  # its states: the angle of attack a moment ago, and whether the flow is separated
            x = [alpha - a.alpha_tau * alpha_dot, jnp.where(alpha > a.hyst_limits[1], 1.0, 0.0)]
            more["x"] = jnp.stack(x)[: a.initial_states(ad.alpha).shape[0]]
        f, m, _ = a.forces_moments(ad, omega, act, jnp.asarray(500.0), **more)
        q = ad.qbar * S
        cx, cy, cz = f / q
        return jnp.stack([-(cx * ca + cz * sa), cy, cx * sa - cz * ca,
                          m[0] / q / b, m[1] / q / c, m[2] / q / b])  # fmt: skip

    al, be = (jnp.asarray(plain[k]) * DEG for k in ("alpha_deg", "beta_deg"))
    de = jnp.asarray(plain["delta_deg"]) * DEG
    z3, z4 = jnp.zeros(3), jnp.zeros(4)
    static = jax.jit(jax.vmap(lambda x: jax.vmap(lambda y: coeff(x, y, z3, z4))(be)))(al)
    hat = 2 * np.sqrt(speed**2 + 0.25) / np.array([b, c, b])

    def damping(x):
        r = jax.jacfwd(lambda o: coeff(x, 0.0, o, z4))(z3).T
        # In an oscillation the angle of attack changes about as fast as the aircraft pitches.
        lag = jax.jacfwd(lambda d: coeff(x, 0.0, z3, z4, d))(0.0) if jsb else 0.0
        return r.at[1].add(lag) * hat[:, None]

    rates = jax.jit(jax.vmap(damping))(al)
    tables, axis = {}, {0: "roll", 1: "pitch", 2: "yaw", 3: "flap"}
    for q in s.surfaces:
        k, share = ways[q.id]
        sign = build.effect_signs(q, np.asarray(cg))[axis[k]]

        def one(x, d, k=k, sign=sign, share=share):
            return share * (coeff(x, 0.0, z3, z4.at[k].set(sign * d)) - coeff(x, 0.0, z3, z4))

        t = jax.jit(jax.vmap(lambda x: jax.vmap(lambda d: one(x, d))(de)))(al)
        tables[q.id] = np.round(np.asarray(t, float), 6).tolist()
    r = lambda t: np.round(np.asarray(t, float), 6).tolist()
    return plain | {
        "reference": {"S": S, "b": b, "c": c, "point": [float(x) for x in cg]},
        "static": r(static), "rates": r(rates), "surfaces": tables, "symmetric": not jsb,
        "e": float(getattr(a, "e", 0.8)), "speed": speed, "basis": "original",
        "notes": ["The tables are the built-in aircraft's, not computed from this model. After a"
                  " change of the shape, compute the estimate again."],
    }  # fmt: skip


# ------------------------------------------------------------------------------- aircraft
def six(d_hinge, wing_, tail_, fin_, ail, flap, elev, rud):
    """Hinges of two ailerons, two flaps, elevator and rudder."""
    h = d_hinge
    return {
        "a1": hinge_of(wing_, -ail[1], -ail[0], h), "a2": hinge_of(wing_, ail[0], ail[1], h),
        "f1": hinge_of(wing_, -flap[1], -flap[0], h), "f2": hinge_of(wing_, flap[0], flap[1], h),
        "e": hinge_of(tail_, -elev, elev, 0.65), "r": hinge_of(fin_, rud[0], rud[1], 0.6, True),
    }  # fmt: skip


NAMES = {"a1": "Aileron left", "a2": "Aileron right", "f1": "Flap left", "f2": "Flap right",
         "e": "Elevator", "r": "Rudder", "e1": "Elevon left", "e2": "Elevon right"}  # fmt: skip
WAYS = {"a1": (0, 0.5), "a2": (0, 0.5), "f1": (3, 0.5), "f2": (3, 0.5), "e": (1, 1.0),
        "r": (2, 1.0)}  # fmt: skip


def conventional(sections, fuse, w, t, v, at, wheels):
    """Bodies of an aeroplane with wing, tail and fin."""
    left = lambda k: (-at[k][1], -at[k][0], 0.75)
    right = lambda k: (*at[k], 0.75)
    flaps = [
        ("a1", *left("ail")),
        ("f1", *left("flap")),
        ("f2", *right("flap")),
        ("a2", *right("ail")),
    ]
    main = wing(sections, w, flaps)
    tail = wing("naca0009", t, [("e", -at["elev"], at["elev"], 0.65)])
    fin = wing("naca0009", v, [("r", *at["rud"], 0.6)], upright=True)
    shape = {"wing": main["wing"], "tail": tail["wing"], "fin": fin["wing"], "fuselage": fuse}
    shape |= {i: main[i] for i in ("a1", "a2", "f1", "f2")} | {"e": tail["e"], "r": fin["r"]}
    return shape | wheels


def aerosonde():
    """Drawn with the centre of gravity 0.62 m behind the nose, at height 0."""
    x, h = -0.62, 0.35
    w = both([(0, x + 0.05, 0.09, 0.19, 0), (1.4478, x + 0.05, 0.10, 0.19, 0)])
    t = both([(0, x - 1.10, 0.02, 0.17, 0), (0.42, x - 1.12, 0.02, 0.13, 0)])
    v = [(0.0, x - 1.06, 0, 0.22, 0), (0.33, x - 1.14, 0, 0.13, 0)]
    at = dict(ail=(0.80, 1.40), flap=(0.12, 0.78), elev=0.40, rud=(0.02, 0.31))
    fuse = body([(0, 0, 0.04, 0.04), (-0.06, 0, 0.12, 0.13), (-0.25, 0, 0.17, 0.18),
                 (-0.80, 0, 0.17, 0.18), (-1.15, 0.01, 0.06, 0.07), (-1.92, 0.02, 0.03, 0.04)],
                4)  # fmt: skip
    d = 0.10
    wheels = {
        "nose wheel": wheel(x + 0.60, 0, h - d / 2, d, 0.03),
        "main wheel left": wheel(x - 0.08, -0.45, h - d / 2, d, 0.03),
        "main wheel right": wheel(x - 0.08, 0.45, h - d / 2, d, 0.03),
    }
    p = REGISTRY["aerosonde"].build().prop
    cp = tuple(float(2 * np.pi * q) for q in p.CQ)
    prop = spec.Propeller(name="20-inch propeller of the Aerosonde model", diameter=0.508,
                          pitch=0.30, mass=0.06, CT=tuple(map(float, p.CT)), CP=cp, offset=0.03,
                          source="Beard and McLain, Small Unmanned Aircraft")  # fmt: skip
    motor = spec.Part(id="motor", kind="motor", name="145 Kv motor", mass=0.6, pos=(0.0, 0, 0),
                      size=(0.05, 0.07, 0.07), propeller=prop, source="as the propeller",
                      data={"kv": 145, "R": 0.037, "i0": 1.5, "i_max": 200, "diameter": 0.07}
                      )  # fmt: skip
    pack = spec.Part(id="battery", kind="battery", name="12S 10 Ah", mass=2.8, pos=(-0.45, 0, 0.0),
                     size=(0.20, 0.12, 0.08), source="our choice: the original has a constant"
                     " 44.4 V and never runs empty",
                     data={"cells": 12, "capacity": 10.0, "R": 0.02, "v_cut": 3.3})  # fmt: skip
    servo = dict(speed=230.0, lag=0.04)
    return dict(
        shape=conventional("naca4412", fuse, w, t, v, at, wheels), cg=(x, 0, 0), cruise=25.0,
        hinges=six(0.75, w, t, v, **at),
        parts=[motor, pack, camera("fpv", "19 mm", (x + 0.35, 0, -0.13))],
        travel={"a1": (25, 25, servo), "a2": (25, 25, servo), "e": (25, 25, servo),
                "r": (25, 25, servo),
                "f1": (0, 30, dict(speed=29.0, lag=0.3)),
                "f2": (0, 30, dict(speed=29.0, lag=0.3))}, ways=WAYS,
        load=("Payload and electronics", (0.2, 0.09, 0.07), (-1.35, -0.3), (-0.035, 0.03)),
        weights={"wing": 1.6, "tail": 0.15, "fin": 0.10, "fuselage": 1.5, "nose": 0.12,
                 "main": 0.12, "": 0.04},
        color="#d9534f",
        notes=[("Aerodynamics, weight, inertia, motor and propeller", "the built-in Aerosonde:"
                " Beard and McLain, Small Unmanned Aircraft (2012)"),
               ("Shape", "drawn to span, wing area and wheel positions of the built-in one. Not"
                " the real Aerosonde, which has a pusher propeller and a tail on two booms"),
               ("Battery", "our choice, 12S 10 Ah. The original has a constant voltage")],
    )  # fmt: skip


def c172p():
    data = json.loads((Path(flying_wing.__file__).parent / "data/c172p.json").read_text())
    pos = {g["name"]: np.array(g["pos_b_m"]) for g in data["gear"]}
    middle = 0.0340468  # the centre of gravity is this far left of the middle
    x = -2.05
    w = both([(0, x + 0.42, 0.95, 1.63, 0), (2.62, x + 0.42, 0.99, 1.63, 0),
              (5.4559, x + 0.30, 1.08, 1.13, 0)])  # fmt: skip
    t = both([(0, x - 4.25, 0.05, 1.35, 0), (1.72, x - 4.50, 0.05, 0.85, 0)])
    v = [(0.10, x - 3.95, 0, 1.55, 0), (1.45, x - 4.85, 0, 0.85, 0)]
    at = dict(ail=(2.75, 5.20), flap=(0.62, 2.60), elev=1.68, rud=(0.14, 1.41))
    fuse = body([(0, -0.28, 0.25, 0.25), (-0.10, -0.25, 0.75, 0.60), (-1.10, -0.15, 1.05, 0.85),
                 (-1.60, 0.20, 1.12, 1.45), (-3.10, 0.20, 1.12, 1.45), (-4.6, 0.12, 0.70, 0.80),
                 (-8.1, 0.10, 0.12, 0.25)], 4)  # fmt: skip
    wheels = {}
    for key, name, d in (("NOSE", "nose wheel", 0.40), ("LEFT_MAIN", "main wheel left", 0.45),
                         ("RIGHT_MAIN", "main wheel right", 0.45)):  # fmt: skip
        g = pos[key]
        wheels[name] = wheel(x + g[0], g[1] - middle, g[2] - d / 2, d, 0.15)
    p = REGISTRY["c172p"].build().prop
    speeds = np.arange(0.0, 66.0, 5.0)
    full, idle = piston_thrust(p, 1.0, speeds), piston_thrust(p, 0.0, np.zeros(1))[0]
    t1 = float(np.mean(full))  # with a fixed propeller it hardly depends on the speed
    unit = spec.Part(id="engine", kind="thruster", name="Engine and propeller (simplified)",
                     mass=140.0, pos=(-0.35, 0, 0.28), size=(0.8, 0.7, 0.5),
                     source="mean thrust of the built-in Cessna up to 65 m/s",
                     data={"t0": round(float(idle), 0), "t1": round(float(t1), 0), "lag": 0.4,
                           "diameter": 1.905})  # fmt: skip
    servo = dict(speed=2800.0, lag=0.005)
    slow = dict(speed=5.0, lag=1.0)
    table = ", ".join(
        f"{a:.0f} N at {q:.0f} m/s" for q, a in zip(speeds[::4], full[::4], strict=True)
    )
    return dict(
        shape=conventional("naca2412", fuse, w, t, v, at, wheels), cg=(x, -middle, 0), cruise=50.0,
        hinges=six(0.75, w, t, v, **at),
        parts=[unit, camera("fpv", "19 mm", (x + 0.05, -0.25, -0.62))],
        travel={"a1": (20, 15, servo), "a2": (20, 15, servo), "e": (28, 23, servo),
                "r": (16, 16, servo), "f1": (0, 30, slow), "f2": (0, 30, slow)}, ways=WAYS,
        load=("Crew and fuel", (0.9, 0.7, 0.7), (-3.0, -1.6), (-0.35, 0.12)),
        weights={"wing": 110.0, "tail": 12.0, "fin": 8.0, "fuselage": 120.0, "nose": 12.0,
                 "main": 12.0,
                 "": 4.0}, color="#e8e8e8",
        notes=[("Aerodynamics, weight, inertia", "the built-in Cessna: JSBSim's c172p"
                " (LGPL-2.1), sampled at 50 m/s and 500 m"),
               ("Engine", "**simplified**: a straight line in the throttle instead of the piston"
                f" engine and propeller. Full throttle: {t1:.0f} N at any speed; the original has"
                f" {table}. At part throttle the original gives less, so the same speed needs a"
                " higher setting there. No torque and no gyroscopic moment of the propeller, no"
                " loss of power with height"),
               ("Left out", "the stall's hysteresis (it stalls and recovers at the same angle)"
                " and the growing effect of flaps on the pitching moment near the stall"),
               ("Slipstream", "JSBSim lets it act on the whole elevator and rudder, the editor's"
                " model only on the part behind the propeller. With power they are 11 to 23 %"
                " weaker here; in a glide they are equal"),
               ("Shape", "drawn to span, wing area and wheel positions of the built-in one")],
    )  # fmt: skip


def piston_thrust(p, throttle, speeds):
    """Steady thrust of the original's engine [N] at sea level."""
    out = []
    for va in speeds:
        w = 200.0
        for _ in range(4000):
            dw, thrust, _ = p.dynamics(jnp.asarray(w), jnp.asarray(va), jnp.asarray(throttle),
                                       jnp.asarray(1.225))  # fmt: skip
            new = float(w + 0.02 * dw)
            if abs(new - w) < 1e-3:
                break
            w = new
        out.append(float(thrust))
    return np.array(out)


def flying_wing_():
    data = flying_wing.load_spec()
    g = data["geometry"]
    x_cg = data["x_cg_from_root_le"]
    v = REGISTRY["flying_wing"].build()
    shape = geometry()
    b, tl, td = g["span"], np.tan(g["sweep_le_deg"] * DEG), np.tan(g["dihedral_deg"] * DEG)
    chord = lambda y: g["root_chord"] + (g["tip_chord"] - g["root_chord"]) * y / (b / 2)

    def hinge(side):
        ends = []
        for y in (g["elevon_y0"], b / 2):
            aft = y * tl + g["elevon_hinge"] * chord(y)
            ends.append((round(-aft, 5), round(side * y, 5), round(-y * td - 0.01 * chord(y), 5)))
        return tuple(ends if side > 0 else ends[::-1])

    p = v.prop
    prop = spec.Propeller(name="7-inch propeller of the built-in wing", diameter=float(p.D),
                          pitch=0.10, mass=0.008, CT=tuple(map(float, p.CT)),
                          CP=tuple(float(2 * np.pi * q) for q in p.CQ), side="behind", offset=0.02,
                          source="the Aerosonde's curves (Beard and McLain)")  # fmt: skip
    back = flying_wing.PROP_X
    motor = spec.Part(id="motor", kind="motor", name="1600 Kv outrunner", mass=0.05,
                      pos=(-back + 0.02, 0, -0.02), size=(0.028, 0.028, 0.028), propeller=prop,
                      reverse=True, source="the built-in wing",
                      data={"kv": 1600, "R": 0.095, "i0": 0.5, "i_max": 60, "diameter": 0.028}
                      )  # fmt: skip
    pack = spec.Part(id="battery", kind="battery", name="3S 2200 mAh", mass=0.17,
                     pos=(-0.03, 0, 0.0), size=(0.105, 0.034, 0.024), source="our choice: the"
                     " original has a constant 11.1 V and never runs empty",
                     data={"cells": 3, "capacity": 2.2, "R": 0.02, "v_cut": 3.3})  # fmt: skip
    servo = dict(speed=345.0, lag=0.03)
    return dict(
        shape={"wing": shape["wing"], "e1": shape["elevon left"], "e2": shape["elevon right"],
               "winglet left": shape["winglet left"], "winglet right": shape["winglet right"],
               "pod": shape["pod"]},
        cg=(-x_cg, 0, 0), cruise=14.0, hinges={"e1": hinge(-1), "e2": hinge(1)},
        parts=[motor, pack, camera("fpv", "19 mm", (0.03, 0, -0.03))],
        travel={"e1": (25, 25, servo), "e2": (25, 25, servo)}, ways=None,
        load=("Electronics", (0.06, 0.035, 0.03), (-0.31, -0.06), (0.085, 0.11)),
        weights={"winglet": 0.008, "wing": 0.25, "pod": 0.04, "": 0.02}, color="#e8a33d",
        notes=[("Shape", "`tools/make_flying_wing_stl.py`, from the design sheet of the built-in"
                " wing"),
               ("Aerodynamics", "the built-in wing's: its own CFD study for lift, drag and"
                " pitching moment, vortex lattice for the rest. The elevons' zero is, as there,"
                " their reflexed position"),
               ("Weight, inertia, motor, propeller", "the built-in wing"),
               ("Battery", "our choice, 3S 2200 mAh. The original has a constant voltage")],
    )  # fmt: skip


PLANES = {"aerosonde": aerosonde, "c172p": c172p, "flying_wing": flying_wing_}
QUADS = ("quad_x250", "quad_x250_acro", "quad_x250_angle")


def make_plane(name: str):
    e = REGISTRY[name]
    v, p = e.build(), PLANES[name]()
    wing_only = p["ways"] is None
    mesh = assemble([(f"{n}.stl", stl(t)) for n, t in p["shape"].items()], "mm", "+z", "+y")
    # The import puts the origin at the nose and halfway up. Hinges and parts have to follow.
    points = np.concatenate([t.reshape(-1, 3) for t in p["shape"].values()])
    shift = np.array([points[:, 0].max(), 0, (points[:, 2].min() + points[:, 2].max()) / 2])
    move = lambda q: tuple(round(float(u), 5) for u in np.asarray(q, float) - shift)
    index = {n: i for i, n in enumerate(mesh.names)}
    whole = {"wing": "wing", "tail": "tail", "fin": "fin", "winglet left": "fin",
             "winglet right": "fin", "fuselage": "fuselage", "pod": "fuselage"}  # fmt: skip
    role = lambda n: whole.get(n, "wheel" if "wheel" in n else "surface")

    def weight(n):
        return next(w for k, w in p["weights"].items() if n.startswith(k))

    bodies = [
        spec.Body(name=NAMES.get(n, n[0].upper() + n[1:]), role=role(n), mass=weight(n),
                  hollow="wheel" not in n)
        for n in mesh.names
    ]  # fmt: skip
    host, surfaces = {"e": "tail", "r": "fin"}, []
    does = {"a": ("roll",), "f": ("flap",), "r": ("yaw",), "e": ("pitch",)}
    for i, hinge in p["hinges"].items():
        up, down, servo = p["travel"][i]
        mix = ("roll", "pitch") if wing_only else does[i[0]]
        surfaces.append(
            spec.Surface(id=i, name=NAMES[i], body=index[i], wing=index[host.get(i, "wing")],
                         hinge=tuple(move(q) for q in hinge), up=up, down=down, **servo,
                         **dict.fromkeys(mix, 1.0))
        )  # fmt: skip
    g = v.gains
    d = lambda x: round(float(x) / DEG, 3)
    control = spec.Control(
        roll=d(g.da_max), pitch=d(g.de_max), yaw=d(g.dr_max), flap=d(g.flap_max),
    )  # fmt: skip
    values = dict(
        bank_max=d(g.phi_max), pitch_max=d(g.theta_max), pitch_offset=d(g.theta_offset),
        **{a: round(float(getattr(g, b)), 4) for a, b in (
            ("kp_roll", "kp_phi"), ("kd_roll", "kd_p"), ("kp_pitch", "kp_theta"),
            ("ki_pitch", "ki_theta"), ("kd_pitch", "kd_q"), ("k_yaw_damp", "k_yaw_damp"))},
    )  # fmt: skip
    s = spec.Spec(
        name=name, title=e.title, description=e.description, color=p["color"], bodies=bodies,
        surfaces=surfaces, control=control, cruise_speed=p["cruise"],
        setups=control_setups(False, values), setup="stabilised",
        parts=[q.model_copy(update={"pos": move(q.pos)}) for q in p["parts"]],
    )  # fmt: skip
    s = s.model_copy(update={"parts": [*s.parts, *importer.tip_lights(s, mesh)]})
    cg = np.array(move(p["cg"]))
    s = heavier(s, mesh, float(v.mass), cg, np.asarray(v.inertia, float), p["load"])
    spec.save(s)
    mesh.save(spec.folder(name) / "mesh.npz")
    plain = estimate.run(name, parts=False)
    if wing_only:  # an elevon is half an aileron and half an elevator
        aero = elevons(v, plain, s, cg, p["cruise"])
    else:
        aero = sampled(v, plain, s, cg, p["cruise"], p["ways"])
    (spec.folder(name) / "aero_estimate.json").write_text(json.dumps(aero))
    return s, v, p["notes"]


class Elevon:
    """The original's aerodynamics with one elevon in place of its elevator."""

    def __init__(self, aero, share):
        self.aero, self.share = aero, jnp.asarray(share)
        self.S, self.b, self.c, self.e = aero.S, aero.b, aero.c, aero.e

    def forces_moments(self, ad, omega, act, height, **kw):
        return self.aero.forces_moments(ad, omega, self.share * act[1], height, **kw)


def elevons(v, plain, s, cg, speed):
    """As ``sampled``, for surfaces that the original mixes itself."""
    out, surfaces, unmix = None, {}, np.asarray(v.surface_unmix)
    for i, q in enumerate(s.surfaces):
        one = dataclasses.replace(v, aero=Elevon(v.aero, unmix[:, i]))
        single = s.model_copy(update={"surfaces": [q]})
        out = sampled(one, plain, single, cg, speed, {q.id: (1, 1.0)})
        surfaces |= out["surfaces"]
    return out | {"surfaces": surfaces}


def fitted_drive(s, v):
    """Propeller, Kv and resistance so that thrust, top speed and lag are the original's."""
    from aircraftsim.fdm.power import motor_lag

    d, rho = 0.127, build.RHO
    k_t, k_q, w_max = float(v.k_thrust), float(v.k_torque), float(v.w_max)
    ct = k_t * 4 * np.pi**2 / (rho * d**4)
    cp = 2 * np.pi * k_q * 4 * np.pi**2 / (rho * d**5)
    prop = s.of("motor")[0].propeller.model_copy(
        update={"name": "5-inch propeller of the built-in quad", "CT": (round(ct, 5), 0, 0),
                "CP": (round(cp, 5), 0, 0), "source": "fitted to the built-in quad, no real"
                " propeller. Constant: the quad model doesn't use the airspeed"}
    )  # fmt: skip
    first, kv, r = s.of("motor")[0], 1700.0, 0.08
    hover = np.sqrt(float(v.mass) * 9.80665 / 4 / k_t)
    for _ in range(60):
        data = first.data | {"kv": kv, "R": r}
        new = {"name": "Motor of the built-in quad", "data": data, "propeller": prop,
               "source": "weight and size of a 2306 motor; Kv and resistance fitted to the"
               " built-in quad"}  # fmt: skip
        parts = [p.model_copy(update=new) if p.kind == "motor" else p for p in s.parts]
        t = s.model_copy(update={"parts": parts})
        m = build.motors(t)[0]
        lag = float(motor_lag(m["K"], m["R"], m["J"], k_q, hover)) + 0.005
        speed = np.mean(build.full_throttle(t, charge=1.0)["speeds"])
        kv = round(kv * (w_max / speed) ** 0.7, 1)
        r = round(float(np.clip(r * (float(v.motor_tau) / lag) ** 0.7, 0.02, 0.5)), 4)
    return t


def at_the_corners(rest) -> list:
    """The same weight and inertia as four small blocks: a flat box as wide as the quad has most of
    its weight near the motors."""
    a, names = 0.009, ("front right", "rear right", "rear left", "front left")
    x, y = (np.sqrt((k**2 - a**2) / 12) for k in rest.size[:2])
    out = []
    for i, (n, kx, ky) in enumerate(zip(names, (1, -1, -1, 1), (1, 1, -1, -1), strict=True)):
        at = np.array(rest.pos) + rest.turned @ [kx * x, ky * y, 0.0]
        out.append(rest.model_copy(update={
            "airflow": None, "rot": (0.0, 0.0, 0.0),  # inside the feet
            "id": f"rest{i + 1}", "name": f"Wiring and screws {n}", "mass": rest.mass / 4,
            "pos": tuple(at.round(5).tolist()), "size": (a, a, rest.size[2])}))  # fmt: skip
    return out


def quad_frame(s) -> list[tuple[str, np.ndarray, str, float]]:
    """(name, triangles, role, weight) of the bodies."""
    canopy = body([(0.047, 0.012, 0.026, 0.045), (0.03, 0.016, 0.046, 0.066),
                   (-0.035, 0.016, 0.046, 0.066), (-0.055, 0.01, 0.03, 0.045)])  # fmt: skip
    out = [("Canopy", canopy, "fuselage", 0.045)]
    names = ("front right", "rear right", "rear left", "front left")
    th = np.linspace(0, 2 * np.pi, 25)[:-1]

    def ring(at, d, h):
        x, y = at[0] + d / 2 * np.cos(th), at[1] + d / 2 * np.sin(th)
        return np.stack([x, y, np.full(24, h)], 1)

    for name, m in zip(names, s.of("motor"), strict=True):
        at = np.array(m.pos[:2])
        r = np.linalg.norm(at)
        c, k = at / r
        arm = body([(r + 0.012, 0, 0.016, 0.006), (r - 0.02, 0, 0.016, 0.006),
                    (0.0, 0, 0.02, 0.006)], power=8.0)  # fmt: skip
        arm = arm @ np.array([[c, k, 0], [-k, c, 0], [0, 0, 1]]) + [0, 0, 0.014]
        case = loft([ring(at, 0.028, 0.012), ring(at, 0.028, -0.009)])
        foot = loft([ring(at, 0.008, 0.04), ring(at, 0.012, 0.015)])
        out += [(f"Arm {name}", arm, "other", 0.012), (f"Motor case {name}", case, "other", 0.0),
                (f"Foot {name}", foot, "skid", 0.002)]  # fmt: skip
    return out


def with_frame(s):
    bodies = quad_frame(s)
    mesh = assemble([(f"{n}.stl", stl(t)) for n, t, *_ in bodies], "mm", "+z", "+y")
    # ``assemble`` puts the origin at the nose; the parts have it in the middle.
    first = np.concatenate([t.reshape(-1, 3) for _, t, *_ in bodies])
    mesh.verts += first.min(0) - mesh.verts.min(0)
    known = {n: (role, m) for n, _, role, m in bodies}
    rows = [spec.Body(name=n, role=known[n][0], mass=known[n][1], hollow=n == "Canopy",
                      weighs="case" not in n) for n in mesh.names]  # fmt: skip
    return s.model_copy(update={"bodies": rows}), mesh


def make_quad(name: str):
    e = REGISTRY[name]
    v = e.build()
    s = importer.sample_quad(name, e.title)
    parts = [p for p in s.parts if p.id != "ballast1"]
    design = "" if name == controllers.DEFAULT else name
    s = s.model_copy(update={"parts": parts, "description": e.description, "setup": "stabilised",
                             "color": e.visual["color"],
                             "setups": setups.usual(True, design=design)})  # fmt: skip
    s = fitted_drive(s, v)
    mid = np.mean([p.pos for p in s.of("motor")], axis=0)
    # The rotors are level with the centre of gravity in the original.
    s, mesh = with_frame(s)
    s = with_rest(s, mesh, float(v.mass), mid, np.asarray(v.inertia, float))
    s = s.model_copy(update={"parts": [*s.parts[:-1], *at_the_corners(s.parts[-1])]})
    spec.save(s)
    mesh.save(spec.folder(name) / "mesh.npz")
    aero = {"source": "estimate", "drag_area": np.asarray(v.cd_area, float).round(5).tolist(),
            "fingerprint": estimate.fingerprint(s, mesh, parts=False)}  # fmt: skip
    (spec.folder(name) / "aero_estimate.json").write_text(json.dumps(aero))
    return s, v, [
        ("Weight, balance, inertia, size", "the built-in quad"),
        ("Motors and propellers", "fitted: they give the built-in quad's thrust, top speed and"
         " lag with a full battery. Choose real ones from the catalogue to see what those do"),
        ("ESCs, battery, camera", "real parts from the catalogue. The built-in quad's battery"
         " never runs empty; here the thrust falls as the battery empties"),
        ("Model", "a simple frame with a canopy, no real product"),
        ("Drag", "typical for the size, as in the original: it doesn't follow from the model. As"
         " soon as the shape is changed, the silhouettes of the model give the drag"),
    ]  # fmt: skip


# ------------------------------------------------------------------------------ comparison
def compare_plane(name, v, e):
    w = e.build(battery=False)
    rows, speed = [], REGISTRY[name].cruise_speed
    for va in (speed, 0.85 * speed, 1.1 * speed):
        a, b = (trim_fixed_wing(q, va, 200.0) for q in (v, w))
        gamma = "" if max(float(a.residual_norm), float(b.residual_norm)) < 0.05 else " (not level)"
        rows += [(f"Angle of attack in level flight at {va:.0f} m/s{gamma} [°]",
                  float(a.alpha) / DEG, float(b.alpha) / DEG),
                 (f"Throttle at {va:.0f} m/s [%]", 100 * float(a.act_cmd[-1]),
                  100 * float(b.act_cmd[-1]))]  # fmt: skip
    return rows, w


def compare_quad(v, w):
    top = lambda q: float(q.top.sum() if hasattr(q, "top") else q.k_thrust * q.w_max**2 * 4)
    return [
        ("Largest thrust / weight", *(top(q) / float(q.mass) / 9.80665 for q in (v, w))),
        ("Hover, share of the largest rotor speed [%]",
         *(100 * np.sqrt(float(q.mass) * 9.80665 / top(q)) for q in (v, w))),
        ("Lag of the motors [ms]", *(1000 * float(q.motor_tau) for q in (v, w))),
    ]  # fmt: skip


def main():
    names = sys.argv[1:] or [*PLANES, *QUADS]
    with tempfile.TemporaryDirectory() as tmp:
        spec.set_root(tmp)
        spec.SHIPPED = Path(tmp) / "none"  # start from nothing, not from what is there
        for name in names:
            s, v, notes = (make_plane if name in PLANES else make_quad)(name)
            e = build.entry(name)
            m = build.total_mass(s, spec.load_mesh(name))
            r = build.report(s, spec.load_mesh(name))
            if name in PLANES:
                rows, w = compare_plane(name, v, e)
            else:
                w = e.build()
                rows = compare_quad(v, w)
            j = np.asarray(v.inertia)
            rows = [("Weight [kg]", float(v.mass), m.mass),
                    *((f"Inertia {a} [kg m²]", j[i, i], m.inertia[i, i])
                      for i, a in enumerate(("Jx", "Jy", "Jz"))), *rows]  # fmt: skip
            print(f"== {name}", r["problems"], r["warnings"])
            print("   rest:", {k: getattr(s.parts[-1], k) for k in ("mass", "pos", "size", "rot")})
            for a, b, c in rows:
                print(f"   {a:62s} {b:10.4g} {c:10.4g}")
            text = [f"# {s.title}: where the data come from\n",
                    "Written by `tools/make_editable.py` from the same aircraft in Python, which"
                    " stays the reference for tests.\n", "| What | Source |\n|---|---|",
                    *(f"| {a} | {b} |" for a, b in notes),
                    "\n| | in Python | here |\n|---|---|---|",
                    *(f"| {a} | {b:.4g} | {c:.4g} |" for a, b, c in rows), ""]  # fmt: skip
            to = OUT / name
            to.mkdir(parents=True, exist_ok=True)
            for f in ("aircraft.json", "mesh.npz", "aero_estimate.json"):
                if (spec.folder(name) / f).is_file():
                    (to / f).write_bytes((spec.folder(name) / f).read_bytes())
            (to / "SOURCES.md").write_text("\n".join(text))


if __name__ == "__main__":
    main()
