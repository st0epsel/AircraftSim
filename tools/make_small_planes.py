"""Build the shipped small aeroplanes: model, weights, equipment and aerodynamic table, in the same
format as the user's own aircraft (aircraft/shipped/<name>/).

    uv run python tools/make_small_planes.py [name ...]      # writes the folders
    uv run python tools/make_small_planes.py --compare       # estimate against published values

Where every number comes from is said in ``sources`` of each aircraft and lands in its SOURCES.md.
Positions: x forward from the tip of the nose (so mostly negative), y right, z down, in m."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from make_flying_wing_stl import loft, outline, stl

from aircraftsim.hangar import build, estimate, importer, parts, setups, spec
from aircraftsim.hangar.stl import assemble

OUT = Path(__file__).parents[1] / "src/aircraftsim/aircraft/shipped"
SLIT = 0.004  # between a wing and its control surface, as a share of the chord


# -------------------------------------------------------------------------------- shapes
def foil(name: str, n: int = 36):
    """x, upper and lower side of a section, its rear slightly blunt."""
    import aerosandbox as asb

    x = 0.5 * (1 - np.cos(np.linspace(0, np.pi, n)))
    a = asb.Airfoil(name)
    t = np.maximum(a.local_thickness(x), 0.008 * x)
    c = a.local_camber(x)
    return x, c + t / 2, c - t / 2


def wing(section, stations, flaps=(), upright=False) -> dict[str, np.ndarray]:
    """``stations``: (span, x of the leading edge, height, chord, twist [deg]) from one end to the
    other; heights count upwards. ``flaps``: (name, from, to, hinge as a share of the chord).
    Fins (``upright``) have their span upwards and their ``height`` to the right."""
    x, up, lo = foil(section)
    st = np.array(stations, float)

    def place(o, s):
        lead, h, c, tw = (np.interp(s, st[:, 0], st[:, k]) for k in range(1, 5))
        t = np.radians(tw)
        px, pz = c * o[:, 0], c * o[:, 1]
        aft, z = px * np.cos(t) + pz * np.sin(t), pz * np.cos(t) - px * np.sin(t)
        s = np.full(len(o), s)
        return np.stack([lead - aft, h + z, -s] if upright else [lead - aft, s, -(h + z)], 1)

    def front(hinge):  # what lies ahead of the hinge, the rest folded onto its rear face
        u, w = np.interp(hinge, x, up), np.interp(hinge, x, lo)
        k, mid = x > hinge, (u + w) / 2
        f = np.linspace(0, 1, k.sum() + 1)[1:] * 0.999
        a, b, c = x.copy(), up.copy(), lo.copy()
        a[k], b[k], c[k] = hinge, u + (mid - u) * f, w + (mid - w) * f
        return outline(a, b, c)

    cuts = sorted({*st[:, 0], *(v for f in flaps for v in f[1:3])})
    rows, out = [], {}
    for a, b in zip(cuts[:-1], cuts[1:], strict=True):
        hinge = next((f[3] for f in flaps if f[1] <= a and b <= f[2]), None)
        o = outline(x, up, lo) if hinge is None else front(hinge)
        n = max(2, int(np.ceil(abs(b - a) / 0.05)) + 1)
        rows += [place(o, s) for s in np.linspace(a, b, n)]
    out["wing"] = loft(rows)
    for name, a, b, hinge in flaps:
        k = np.linspace(hinge + SLIT, 1, 14)
        o = outline(k, np.interp(k, x, up), np.interp(k, x, lo))
        out[name] = loft([place(o, s) for s in np.linspace(a + 0.0015, b - 0.0015, 12)])
    return out


def body(sections, power=2.6, n=32) -> np.ndarray:
    """A fuselage through (x, height of the middle, width, height): rounded boxes."""
    th = np.linspace(0, 2 * np.pi, n + 1)[:-1] + np.pi / n
    c, s = np.cos(th), np.sin(th)
    y, z = np.sign(c) * np.abs(c) ** (2 / power), np.sign(s) * np.abs(s) ** (2 / power)
    sec = np.array(sections, float)
    k = np.sort(np.unique(np.r_[np.linspace(sec[0, 0], sec[-1, 0], 40), sec[:, 0]]))[::-1]
    at = lambda i: np.interp(-k, -sec[:, 0], sec[:, i])
    return loft([np.stack([np.full(n, a), w / 2 * y, -(h + t / 2 * z)], 1)
                 for a, h, w, t in zip(k, at(1), at(2), at(3), strict=True)])  # fmt: skip


def wheel(x, y, z, d, width=0.02):
    th = np.linspace(0, 2 * np.pi, 25)[:-1]
    ring = lambda s: np.stack([x + d / 2 * np.cos(th), np.full(24, s), z + d / 2 * np.sin(th)], 1)
    return loft([ring(y - width / 2), ring(y + width / 2)])


# ------------------------------------------------------------------------------ equipment
def find(kind, name):
    return next(x for x in parts.catalogue()[kind] if name in x["name"])


def part(id, kind, name, pos, **more):
    k = {"battery": "batteries", "esc": "escs", "motor": "motors", "servo": "servos"}
    return importer.new_part(id, kind, find(k.get(kind, "other"), name), pos, **more)


def camera(id, name, pos, **data):
    p = part(id, "camera", name, pos)
    return p.model_copy(update={"data": p.data | data})


def surface(id, name, body, hinge, **more):
    return dict(id=id, name=name, body=body, hinge=hinge, **more)  # (body: its name)


def hinge_of(stations, a, b, share, upright=False):
    """Ends of a hinge line on the middle of a wing's section."""
    st = np.array(stations, float)
    out = []
    for s in (a, b):
        lead, h, c, tw = (np.interp(s, st[:, 0], st[:, k]) for k in range(1, 5))
        h -= share * c * np.sin(np.radians(tw))
        p = (lead - share * c, h, -s) if upright else (lead - share * c, s, -h)
        out.append(tuple(round(float(v), 5) for v in p))
    return tuple(out)


def both(stations):
    """A wing from the left tip to the right one, given by its right half."""
    return [(-s, *r) for s, *r in stations[::-1] if s > 0] + list(stations)


# ------------------------------------------------------------------------------- aircraft
UMN = "University of Minnesota, UAV simulation, Ultrastick_config.m (2011)"


def ultra_stick():
    w = both([(0, -0.23, 0.045, 0.2439, 0), (0.635, -0.23, 0.045, 0.2439, 0)])
    t = both([(0, -0.88, 0.0, 0.17, 0), (0.24, -0.885, 0.0, 0.165, 0)])
    v = [(0.0, -0.84, 0, 0.23, 0), (0.17, -0.90, 0, 0.15, 0)]
    main = wing("naca1414", w, [("a1", -0.60, -0.10, 0.78), ("a2", 0.10, 0.60, 0.78)])
    tail = wing("naca0008", t, [("e", -0.235, 0.235, 0.70)])
    fin = wing("naca0008", v, [("r", 0.005, 0.165, 0.60)], upright=True)
    fuse = body([(0, 0, 0.03, 0.03), (-0.03, 0, 0.075, 0.085), (-0.2, 0, 0.09, 0.105),
                 (-0.45, 0, 0.09, 0.105), (-0.85, 0, 0.05, 0.06),
                 (-1.06, 0, 0.012, 0.05)], 5)  # fmt: skip
    legs = [wheel(-0.205, s * 0.16, 0.20, 0.07) for s in (-1, 1)] + [wheel(-1.0, 0, 0.075, 0.03)]
    shape = {"wing": main["wing"], "tail": tail["wing"], "fin": fin["wing"], "fuselage": fuse,
             "aileron left": main["a1"], "aileron right": main["a2"], "elevator": tail["e"],
             "rudder": fin["r"], "wheel left": legs[0], "wheel right": legs[1],
             "tail wheel": legs[2]}  # fmt: skip
    mass = {"wing": 0.36, "tail": 0.030, "fin": 0.014, "fuselage": 0.22, "aileron left": 0.025,
            "aileron right": 0.025, "elevator": 0.012, "rudder": 0.007, "wheel left": 0.055,
            "wheel right": 0.055, "tail wheel": 0.008}  # fmt: skip
    prop = spec.Propeller(name="APC 12x6E", diameter=0.3048, pitch=0.1524, mass=0.03,
                          CT=UMN_CT, CP=UMN_CP,
                          source=f"{UMN}: wind tunnel, January 2011")  # fmt: skip
    motor = spec.Part(id="motor", kind="motor", name="E-flite Power 25, 870 Kv", mass=0.19,
                      pos=(0.012, 0, 0), size=(0.054, 0.035, 0.035), propeller=prop,
                      data={"kv": 870, "R": 0.03, "i0": 2.4, "i_max": 44, "diameter": 0.035},
                      source="Data sheet values; the resistance is chosen so that full throttle"
                      " gives the measured 240 W")  # fmt: skip
    items = [motor, part("esc", "esc", "40A", (-0.10, 0, 0.0)),
             part("battery", "battery", "3S 3000", (-0.13, 0, 0.0)),
             part("rx", "receiver", "with antennas", (-0.33, 0, 0.0)),
             part("s1", "servo", "HS-65", (-0.36, -0.35, -0.045)),
             part("s2", "servo", "HS-65", (-0.36, 0.35, -0.045)),
             part("s3", "servo", "HS-65", (-0.42, -0.02, 0.0)),
             part("s4", "servo", "HS-65", (-0.42, 0.02, 0.0)),
             camera("fpv", "19 mm", (-0.20, 0, -0.085))]  # fmt: skip
    servo = dict(speed=150.0, lag=0.02, up=25, down=25)
    return dict(
        title="Ultra Stick 25e", color="#d8433b", shape=shape, mass=mass, parts=items,
        roles={"wing": "wing", "tail": "tail", "fin": "fin", "fuselage": "fuselage"},
        surfaces=[
            surface("a1", "Aileron left", "aileron left", hinge_of(w, -0.60, -0.10, 0.78),
                    roll=1, **servo),
            surface("a2", "Aileron right", "aileron right", hinge_of(w, 0.10, 0.60, 0.78),
                    roll=1, **servo),
            surface("e", "Elevator", "elevator", hinge_of(t, -0.235, 0.235, 0.70),
                    pitch=1, **servo),
            surface("r", "Rudder", "rudder", hinge_of(v, 0.005, 0.165, 0.60, True), yaw=1, **servo),
        ],
        control=dict(roll=20, pitch=16, yaw=22, kp_roll=0.7, kd_roll=0.05, kp_pitch=1.0,
                     ki_pitch=0.5, kd_pitch=0.08, k_yaw_damp=0.1),
        total=1.959, balance=0.222 + 0.075, published=UMN_AERO, cruise=17.0,
        description="Sport aerobatic aeroplane for beginners in aerobatics, flown as a research"
        " aircraft at the University of Minnesota. Rolls quickly, stalls gently, lands slowly.",
        sources=[
            ("Weight 1.959 kg, centre of gravity, wing area, span, chord", UMN),
            ("Lift, drag, moments, damping, control surfaces", f"{UMN}: identified from flights"
             " and wind-tunnel tests. Beyond 8° the shape of the stall is our own estimate"),
            ("Propeller", f"{UMN}: their own wind-tunnel test of an APC 12x6E"),
            ("Motor", f"{UMN} measured 240 W at full throttle; the electrical data are typical"),
            ("Moments of inertia", "from the weights of the parts, compared below"),
            ("Outline of fuselage and tail", "drawn to fit the published dimensions, not measured"),
        ],
        inertia={"Jx": 0.07151, "Jy": 0.08636, "Jz": 0.15364},
    )  # fmt: skip


# --------------------------------------------------------------------- hover and wing flight
OWN = "our own design, not a real aircraft; parts from the catalogue with their sources"


def _airframe(rear: float):
    """Wing, tail and fuselage of the two that can hover. ``rear``: where the tail begins."""
    w = both([(0, -0.31, 0.05, 0.25, 1.5), (0.35, -0.31, 0.05, 0.25, 1.5),
              (0.75, -0.335, 0.075, 0.19, 0.0)])  # fmt: skip
    main = wing("naca2412", w, [("a1", -0.72, -0.38, 0.75), ("a2", 0.38, 0.72, 0.75)])
    fuse = body([(0, 0, 0.03, 0.03), (-0.05, 0, 0.09, 0.09), (-0.2, 0, 0.12, 0.12),
                 (-0.55, 0, 0.12, 0.12), (rear, 0, 0.05, 0.05)], 5)  # fmt: skip
    return w, main, fuse


def _ailerons(w, servo):
    return [surface("a1", "Aileron left", "aileron left", hinge_of(w, -0.72, -0.38, 0.75),
                    roll=1, **servo),
            surface("a2", "Aileron right", "aileron right", hinge_of(w, 0.38, 0.72, 0.75),
                    roll=1, **servo)]  # fmt: skip


def _drive(id, name, pos, prop="APC Thin Electric 10x5", motor="AT2814 KV900", side="front", **kw):
    p = importer.new_propeller(find("propellers", prop)).model_copy(update={"side": side})
    q = part(id, "motor", motor, pos, propeller=p, **kw)
    return q.model_copy(update={"name": name})


def winged_quad():
    w, main, fuse = _airframe(-0.68)
    y0 = 0.29
    t = both([(0, -0.97, 0.0, 0.15, 0), (y0, -0.97, 0.0, 0.15, 0)])
    v = [(0.0, -0.93, 0, 0.20, 0), (0.19, -0.99, 0, 0.13, 0)]
    tail = wing("naca0008", t, [("e", -y0 + 0.02, y0 - 0.02, 0.68)])
    fin = wing("naca0008", v, [("r", 0.01, 0.18, 0.62)], upright=True)
    at = lambda tri, y: tri + np.array([0, y, 0])
    boom = body([(-0.06, 0, 0.02, 0.02), (-0.08, 0, 0.03, 0.03), (-1.10, 0, 0.02, 0.02)], 3)
    foot = lambda x, y: wheel(x, y, 0.095, 0.06, 0.02)
    shape = {"wing": main["wing"], "tail": tail["wing"], "fin left": at(fin["wing"], -y0),
             "fin right": at(fin["wing"], y0), "fuselage": fuse, "boom left": at(boom, -y0),
             "boom right": at(boom, y0), "aileron left": main["a1"], "aileron right": main["a2"],
             "elevator": tail["e"], "rudder left": at(fin["r"], -y0),
             "rudder right": at(fin["r"], y0),
             **{f"foot {i + 1}": foot(x, y) for i, (x, y) in enumerate(
                 ((-0.12, -y0), (-0.12, y0), (-0.72, -y0), (-0.72, y0)))}}  # fmt: skip
    mass = {"wing": 0.42, "tail": 0.04, "fin left": 0.015, "fin right": 0.015, "fuselage": 0.25,
            "boom left": 0.07, "boom right": 0.07, "aileron left": 0.018, "aileron right": 0.018,
            "elevator": 0.012, "rudder left": 0.006, "rudder right": 0.006,
            **{f"foot {i}": 0.008 for i in range(1, 5)}}  # fmt: skip
    ahead, back = -0.10, -0.70
    corners = ((ahead, y0, False), (back, y0, True), (back, -y0, False), (ahead, -y0, True))
    where = ("front right", "rear right", "rear left", "front left")
    items = [_drive(f"m{i + 1}", f"Lift motor {n}", (x, y, -0.035), tilt=90.0, reverse=r)
             for i, (n, (x, y, r)) in enumerate(zip(where, corners, strict=True))]  # fmt: skip
    items += [
        _drive("m5", "Pusher", (-0.68, 0, 0.0), "APC Thin Electric 8x6", "AT2814 KV1050",
               side="behind", reverse=True),
        *(part(f"esc{i + 1}", "esc", "40A", (x, y, 0.0))
          for i, (x, y, _) in enumerate(((-0.2, y0, 0), (-0.6, y0, 0), (-0.6, -y0, 0),
                                         (-0.2, -y0, 0), (-0.55, 0, 0)))),
        part("battery", "battery", "4S 5000", (-0.25, 0, 0.0)),
        part("rx", "receiver", "with antennas", (-0.45, 0, 0.0)),
        part("s1", "servo", "HS-65", (-0.45, -0.5, -0.06)),
        part("s2", "servo", "HS-65", (-0.45, 0.5, -0.06)),
        part("s3", "servo", "HS-65", (-0.99, 0.0, 0.0)),
        part("s4", "servo", "HS-65", (-1.0, -y0, 0.0)),
        part("s5", "servo", "HS-65", (-1.0, y0, 0.0)),
        camera("fpv", "19 mm", (-0.03, 0, -0.03)),
    ]  # fmt: skip
    servo = dict(speed=300.0, lag=0.03, up=25, down=25)
    turn = lambda side: tuple((x, side * y0, z) for x, _, z in hinge_of(v, 0.01, 0.18, 0.62, True))
    return dict(
        title="Winged quad 1.5 m", color="#e0e4ea", shape=shape, mass=mass, parts=items,
        roles={"wing": "wing", "tail": "tail", "fin left": "fin", "fin right": "fin",
               "fuselage": "fuselage", "boom left": "other", "boom right": "other",
               **{f"foot {i}": "skid" for i in range(1, 5)}},
        surfaces=[*_ailerons(w, servo),
                  surface("e", "Elevator", "elevator",
                          hinge_of(t, -y0 + 0.02, y0 - 0.02, 0.68), pitch=1, **servo),
                  surface("r1", "Rudder left", "rudder left", turn(-1), yaw=1, **servo),
                  surface("r2", "Rudder right", "rudder right", turn(1), yaw=1, **servo)],
        control=dict(roll=18, pitch=16, yaw=20, kp_roll=0.7, kd_roll=0.06, kp_pitch=1.0,
                     ki_pitch=0.5, kd_pitch=0.1, k_yaw_damp=0.1),
        values=HOVER_2KG, hovers=True, total=2.75, margin=0.12, cruise=18.0,
        description="Takes off and hovers like a quad, then flies on its wing with a pusher"
        " propeller. The switch or key for the transition changes between the two.",
        sources=[("Everything", OWN)],
    )  # fmt: skip


def tiltrotor():
    w, main, fuse = _airframe(-1.12)
    y0 = 0.30
    t = both([(0, -1.02, 0.0, 0.16, 0), (0.27, -1.04, 0.0, 0.13, 0)])
    v = [(0.0, -0.99, 0, 0.20, 0), (0.21, -1.05, 0, 0.13, 0)]
    tail = wing("naca0008", t, [("e", -0.26, 0.26, 0.68)])
    fin = wing("naca0008", v, [("r", 0.03, 0.20, 0.62)], upright=True)
    pod = body([(-0.15, 0, 0.02, 0.02), (-0.17, 0, 0.035, 0.035), (-0.36, 0, 0.035, 0.035),
                (-0.5, 0, 0.02, 0.02)], 3)  # fmt: skip
    foot = lambda x, y, z=0.13: wheel(x, y, z, 0.06, 0.02)
    shape = {"wing": main["wing"], "tail": tail["wing"], "fin": fin["wing"], "fuselage": fuse,
             "pod left": pod + [0, -y0, -0.05], "pod right": pod + [0, y0, -0.05],
             "aileron left": main["a1"], "aileron right": main["a2"], "elevator": tail["e"],
             "rudder": fin["r"], "foot 1": foot(-0.22, -0.15), "foot 2": foot(-0.22, 0.15),
             "foot 3": foot(-0.90, 0.0)}  # fmt: skip
    mass = {"wing": 0.42, "tail": 0.035, "fin": 0.018, "fuselage": 0.32, "pod left": 0.03,
            "pod right": 0.03, "aileron left": 0.018, "aileron right": 0.018, "elevator": 0.012,
            "rudder": 0.007, "foot 1": 0.015, "foot 2": 0.015, "foot 3": 0.01}  # fmt: skip
    items = [
        _drive("m1", "Motor right", (-0.105, y0, -0.05), mount="t2", reverse=True),
        _drive("m2", "Motor left", (-0.105, -y0, -0.05), mount="t1"),
        _drive("m3", "Motor rear", (-0.83, 0, -0.045), tilt=90.0),
        *(spec.Part(id=i, kind="tilt", name=f"Tilt {n}", mass=0.02, pos=(-0.15, s * y0, -0.05),
                    size=(0.03, 0.03, 0.03), low=0.0, high=115.0, speed=150.0, lag=0.04)
          for i, n, s in (("t1", "left", -1), ("t2", "right", 1))),
        *(part(f"esc{i + 1}", "esc", "40A", p)
          for i, p in enumerate(((-0.3, y0, -0.05), (-0.3, -y0, -0.05), (-0.7, 0, 0)))),
        part("battery", "battery", "4S 3300", (-0.25, 0, 0.0)),
        part("rx", "receiver", "with antennas", (-0.45, 0, 0.0)),
        part("s1", "servo", "HS-65", (-0.45, -0.5, -0.06)),
        part("s2", "servo", "HS-65", (-0.45, 0.5, -0.06)),
        part("s3", "servo", "HS-65", (-1.0, -0.01, 0.0)),
        part("s4", "servo", "HS-65", (-1.0, 0.01, 0.0)),
        part("s5", "servo", "HS-65", (-0.18, -y0, -0.05), mount="t1"),
        part("s6", "servo", "HS-65", (-0.18, y0, -0.05), mount="t2"),
        camera("fpv", "19 mm", (-0.03, 0, -0.03)),
    ]  # fmt: skip
    servo = dict(speed=300.0, lag=0.03, up=25, down=25)
    return dict(
        title="Tiltrotor 1.5 m", color="#d9a441", shape=shape, mass=mass, parts=items,
        roles={"wing": "wing", "tail": "tail", "fin": "fin", "fuselage": "fuselage",
               "pod left": "other", "pod right": "other",
               **{f"foot {i}": "skid" for i in range(1, 4)}},
        surfaces=[*_ailerons(w, servo),
                  surface("e", "Elevator", "elevator", hinge_of(t, -0.26, 0.26, 0.68), pitch=1,
                          **servo),
                  surface("r", "Rudder", "rudder", hinge_of(v, 0.03, 0.20, 0.62, True), yaw=1,
                          **servo)],
        control=dict(roll=18, pitch=16, yaw=20, kp_roll=0.7, kd_roll=0.06, kp_pitch=1.0,
                     ki_pitch=0.5, kd_pitch=0.1, k_yaw_damp=0.1),
        values=HOVER_2KG, hovers=True, total=2.15, margin=0.12, cruise=17.0,
        description="Two motors at the wing tilt from hover to wing flight, the third at the rear"
        " only lifts. In hover it yaws by tilting left and right against each other.",
        sources=[("Everything", OWN)],
    )  # fmt: skip


#: Slower motors than a racing quad's, so softer values (``tuning.suggest``, then flown).
HOVER_2KG = {"p_roll": 7.5, "p_pitch": 7.5, "p_yaw": 3.9, "i_roll": 3.1, "i_pitch": 3.1,
             "i_yaw": 3.0, "d_roll": 0.0, "d_pitch": 0.0, "level": 2.8, "tilt": 30.0,
             "rate_center_roll": 90.0, "rate_center_pitch": 90.0, "rate_center_yaw": 60.0,
             "rate_max_roll": 200.0, "rate_max_pitch": 200.0, "rate_max_yaw": 90.0}  # fmt: skip

# Quadratic fits, 0 < J < 0.62, to the published polynomials of fourth order.
# Standstill counts more, because take-off and hovering need it.
_J = np.linspace(0, 0.62, 60)
_W = 1 + 6 * np.exp(-_J / 0.04)
UMN_CT = tuple(
    np.polyfit(_J, np.polyval([-0.4314, 1.08, -0.896, 0.1089, 0.0604], _J), 2, w=_W)[::-1]
)
UMN_CP = tuple(
    np.polyfit(_J, np.polyval([0.5054, -0.5304, 0.0412, 0.01664, 0.0223], _J), 2, w=_W)[::-1]
)
#: Per radian; signs of the source: aileron positive rolls left, the others as here.
UMN_AERO = {
    "S": 0.3097, "b": 1.27, "c": 0.25, "arm": 0.222 - 0.2175,  # the CG behind their point
    "CL0": 0.1086, "CLa": 4.58, "CLq": 6.1639, "CDmin": 0.0434, "CLmin": 0.23, "e": 0.75,
    "Cm0": -0.0278, "Cma": -0.7230, "Cmq": -13.5664, "Cmde": -0.8488,
    "CYb": -0.4889, "Clb": -0.0545, "Cnb": 0.0723, "CYp": -0.0375, "Clp": -0.4496, "Cnp": 0.1180,
    "CYr": 0.1500, "Clr": 0.1086, "Cnr": -0.1833, "Clda": 0.1646, "Cnda": -0.0574,
    "CYdr": 0.1913, "Cldr": 0.0115, "Cndr": -0.1811,
}  # fmt: skip


def racing_wing():
    b, cr, ct, sweep, dihedral = 1.30, 0.30, 0.17, 28.0, 1.0
    tl = np.tan(np.radians(sweep))
    at = lambda y, tw: (y, -0.06 - y * tl, y * np.tan(np.radians(dihedral)),
                        cr + (ct - cr) * y / (b / 2), tw)  # fmt: skip
    w = both([at(0, 0.0), at(0.09, 0.0), at(b / 2, -2.0)])
    x_tip = -0.06 - b / 2 * tl
    f = [(-0.045, x_tip + 0.0, 0, 0.19, 0), (0.13, x_tip - 0.075, 0, 0.10, 0)]
    main = wing("mh60", w, [("e1", -0.63, -0.12, 0.78), ("e2", 0.12, 0.63, 0.78)])
    tips = [np.array([0, s * (b / 2 + 0.004), 0]) + _thin(f) for s in (-1, 1)]
    pod = body([(0, 0, 0.012, 0.012), (-0.03, 0.0, 0.05, 0.045), (-0.12, 0.002, 0.075, 0.062),
                (-0.25, 0.002, 0.075, 0.058), (-0.36, 0.004, 0.045, 0.045)])  # fmt: skip
    shape = {"wing": main["wing"], "winglet left": tips[0], "winglet right": tips[1], "pod": pod,
             "elevon left": main["e1"], "elevon right": main["e2"]}  # fmt: skip
    mass = {"wing": 0.52, "winglet left": 0.02, "winglet right": 0.02, "pod": 0.10,
            "elevon left": 0.022, "elevon right": 0.022}  # fmt: skip
    prop = importer.new_propeller(find("propellers", "8x6"))
    motor = part("motor", "motor", "AT2814 KV1200", (-0.385, 0, -0.004), propeller=prop)
    items = [motor.model_copy(update={"reverse": True}),
             part("esc", "esc", "50 A", (-0.27, 0, 0.0)),
             part("battery", "battery", "4S 3300", (-0.12, 0, 0.0)),
             part("rx", "receiver", "with antennas", (-0.24, 0, 0.0)),
             part("s1", "servo", "HS-65", (-0.30, -0.22, -0.005)),
             part("s2", "servo", "HS-65", (-0.30, 0.22, -0.005)),
             camera("fpv", "19 mm", (-0.02, 0, -0.03))]  # fmt: skip
    servo = dict(speed=545.0, lag=0.025, up=22, down=22, roll=1, pitch=1)
    return dict(
        title="Racing wing", color="#f08c2e", shape=shape, mass=mass, parts=items,
        roles={"wing": "wing", "winglet left": "fin", "winglet right": "fin", "pod": "fuselage"},
        surfaces=[
            surface("e1", "Elevon left", "elevon left", hinge_of(w, -0.63, -0.12, 0.78), **servo),
            surface("e2", "Elevon right", "elevon right", hinge_of(w, 0.12, 0.63, 0.78), **servo),
        ],
        control=dict(roll=13, pitch=11, yaw=0, kp_roll=0.5, kd_roll=0.03, kp_pitch=0.9,
                     ki_pitch=0.5, kd_pitch=0.06, k_yaw_damp=0.0),
        total=1.55, margin=0.08, cruise=21.0,
        description="Foam racing wing of the Zagi kind: heavy for its size, strong motor, quick in"
        " roll. Thrown by hand, lands on its belly.",
        sources=[
            ("Outline", "own design in the size of the Zagi flying wings (1.2 to 1.5 m)"),
            ("Aerodynamics", "computed: our quick estimate (vortex lattice and NeuralFoil)"),
            ("Why not the published values", "Beard and McLain print coefficients of a Zagi in"
             " Small Unmanned Aircraft, appendix E, but say themselves that there are problems"
             " with them (github.com/byu-magicc/mavsim_public)"),
            ("Motor, propeller, battery, servos", "data sheets, see the parts"),
            ("Weights of wing and pod", "typical for foam wings of this size"),
        ],
    )  # fmt: skip


def _thin(stations):
    return wing("naca0006", stations, upright=True)["wing"]


def pylon_racer():
    c, half = 0.2495, 0.6475
    w = both([(0, -0.235, -0.012, c, 0.5), (half, -0.235, 0.004, c, 0.5)])
    t = both([(0, -0.86, 0.012, 0.125, 0), (0.22, -0.875, 0.012, 0.095, 0)])
    v = [(0.0, -0.80, 0, 0.18, 0), (0.15, -0.88, 0, 0.09, 0)]
    main = wing("naca1412", w, [("a1", -0.60, -0.16, 0.82), ("a2", 0.16, 0.60, 0.82)])
    tail = wing("naca0008", t, [("e", -0.215, 0.215, 0.72)])
    fin = wing("naca0008", v, [("r", 0.03, 0.145, 0.68)], upright=True)
    fuse = body([(0, 0, 0.02, 0.02), (-0.04, 0, 0.06, 0.06), (-0.20, 0, 0.074, 0.09),
                 (-0.46, 0, 0.074, 0.09), (-0.80, 0.006, 0.035, 0.045),
                 (-0.985, 0.01, 0.014, 0.022)], 4)  # fmt: skip
    legs = [wheel(-0.245, s * 0.16, 0.165, 0.057) for s in (-1, 1)] + [
        wheel(-0.95, 0, 0.045, 0.02, 0.008)
    ]
    shape = {"wing": main["wing"], "tail": tail["wing"], "fin": fin["wing"], "fuselage": fuse,
             "aileron left": main["a1"], "aileron right": main["a2"], "elevator": tail["e"],
             "rudder": fin["r"], "wheel left": legs[0], "wheel right": legs[1],
             "tail wheel": legs[2]}  # fmt: skip
    mass = {"wing": 0.42, "tail": 0.035, "fin": 0.018, "fuselage": 0.36, "aileron left": 0.02,
            "aileron right": 0.02, "elevator": 0.012, "rudder": 0.007, "wheel left": 0.04,
            "wheel right": 0.04, "tail wheel": 0.006}  # fmt: skip
    prop = importer.new_propeller(find("propellers", "8x6"))
    # A little right thrust against the pull to the left at take-off, as usual on models.
    items = [part("motor", "motor", "AT2814 KV1200", (0.012, 0, 0), propeller=prop, toe=1.0),
             part("esc", "esc", "50 A", (-0.10, 0, 0.02)),
             part("battery", "battery", "4S 3300", (-0.17, 0, 0.0)),
             part("rx", "receiver", "with antennas", (-0.33, 0, 0.0)),
             part("s1", "servo", "HS-65", (-0.38, -0.36, 0.006)),
             part("s2", "servo", "HS-65", (-0.38, 0.36, 0.006)),
             part("s3", "servo", "HS-65", (-0.42, -0.015, 0.0)),
             part("s4", "servo", "HS-65", (-0.42, 0.015, 0.0)),
             camera("fpv", "19 mm", (-0.18, 0, -0.06))]  # fmt: skip
    servo = dict(speed=545.0, lag=0.025, up=20, down=20)
    return dict(
        title="Pylon racer", color="#2f7fd6", shape=shape, mass=mass, parts=items,
        roles={"wing": "wing", "tail": "tail", "fin": "fin", "fuselage": "fuselage"},
        surfaces=[
            surface("a1", "Aileron left", "aileron left", hinge_of(w, -0.60, -0.16, 0.82),
                    roll=1, **servo),
            surface("a2", "Aileron right", "aileron right", hinge_of(w, 0.16, 0.60, 0.82),
                    roll=1, **servo),
            surface("e", "Elevator", "elevator", hinge_of(t, -0.215, 0.215, 0.72),
                    pitch=1, **servo),
            surface("r", "Rudder", "rudder", hinge_of(v, 0.03, 0.145, 0.68, True), yaw=1, **servo),
        ],
        control=dict(roll=9, pitch=9, yaw=15, kp_roll=0.35, kd_roll=0.02, kp_pitch=0.8,
                     ki_pitch=0.5, kd_pitch=0.05, k_yaw_damp=0.2),
        total=1.75, margin=0.10, cruise=25.0,
        description="Racing aeroplane to the dimensions of the class Quickie 500, with an electric"
        " motor. Fast and slippery; plan the landing early.",
        sources=[
            ("Dimensions", "AMA pylon racing rules, event 428 (Quickie 500): span 50 to 52 in, at"
             " least 500 sq in of wing, constant chord, section at least 1 3/16 in thick,"
             " fuselage at least 3 1/2 in deep and 2 7/8 in wide, at least 3 3/4 lb"),
            ("Aerodynamics", "computed: our quick estimate (vortex lattice and NeuralFoil)"),
            ("Motor", "not of the class, which uses combustion engines: a 2814 outrunner on 4S,"
             " data sheet"),
            ("Tail, outline of the fuselage, weights of the parts", "own design"),
        ],
    )  # fmt: skip


PLANES = {"ultra_stick": ultra_stick, "racing_wing": racing_wing, "pylon_racer": pylon_racer,
          "winged_quad": winged_quad, "tiltrotor": tiltrotor}  # fmt: skip


# --------------------------------------------------------------------------------- tables
def published(est: dict, p: dict) -> dict:
    """The estimate, corrected to published derivatives. Up to 8 degrees they count alone, beyond
    that the estimate's stall goes on from there, as with points of the wind tunnel."""
    a, b, d = (np.array(est[k], float) for k in ("alpha_deg", "beta_deg", "delta_deg"))
    r = est["reference"]
    S, B, C = (
        p["S"] / r["S"],
        p["S"] * p["b"] / (r["S"] * r["b"]),
        p["S"] * p["c"] / (r["S"] * r["c"]),
    )
    ar, x = p["b"] ** 2 / p["S"], np.radians(np.clip(a, -8, 8))
    cl = p["CL0"] + p["CLa"] * x
    want = np.zeros((len(a), 6))
    want[:, 0] = S * (p["CDmin"] + (cl - p["CLmin"]) ** 2 / (np.pi * p["e"] * ar))
    want[:, 2] = S * cl
    # Their moments are about a point ahead of the CG; ours about the estimate's.
    cma = p["Cma"] + p["CLa"] * p["arm"] / p["c"]
    cm0 = p["Cm0"] + p["CL0"] * p["arm"] / p["c"]
    static, j0 = np.array(est["static"]), int(np.argmin(np.abs(b)))
    at = lambda t, v: np.stack([np.interp(v, a, t[:, k]) for k in range(6)], 1)
    inside = np.clip(a, -8, 8)
    here = at(static[:, j0], inside)
    normal = want[:, 2] * np.cos(x) + want[:, 0] * np.sin(x)
    axial = want[:, 0] * np.cos(x) - want[:, 2] * np.sin(x)
    off = (np.array(p["cg"]) - r["point"]) / r["c"]  # from the estimate's point, in chords
    want[:, 4] = C * (cm0 + cma * np.sin(x)) + off[0] * normal - off[2] * axial
    new = static + (want - here)[:, None]
    # --- sideslip: side force and moments grow with sin(beta), as strongly as published
    bt = np.radians(b)
    small = np.abs(b) <= 10
    ok = (a >= -4) & (a <= 8)
    for k, name, scale in ((1, "CYb", S), (3, "Clb", B), (5, "Cnb", B)):
        mine = np.polyfit(bt[small], static[ok][:, small, k].mean(0), 1)[0]
        new[:, :, k] += (scale * p[name] - mine) * np.sin(bt) * np.cos(np.radians(a))[:, None]
    # --- damping and control
    rates = np.array(est["rates"])
    fade = rates[:, 0, 3] / np.mean(rates[ok][:, 0, 3])  # a stalled wing damps less
    for i, names in enumerate((("CYp", "Clp", "Cnp"), None, ("CYr", "Clr", "Cnr"))):
        for k, n, scale in zip((1, 3, 5), names or (), (S, B, B), strict=False):
            rates[:, i, k] = scale * p[n] * fade * (r["b"] / p["b"]) ** -1
    rates[:, 1, 2], rates[:, 1, 4] = S * p["CLq"] * fade, C * p["Cmq"] * fade
    tables, note = {i: np.array(t) for i, t in est["surfaces"].items()}, {}
    k0, dp = int(np.argmin(np.abs(a - 2))), int(np.argmin(np.abs(d - 10)))
    slope = lambda i, k: (
        (tables[i][k0, dp, k] - tables[i][k0, dp - 2 * (dp - len(d) // 2), k])
        / (np.radians(d[dp]) * 2)
    )
    pick = {"e": (4, C * p["Cmde"]), "r": (5, None), "a1": (3, None), "a2": (3, None)}
    want_ = {"r": abs(B * p["Cndr"]), "a1": abs(B * p["Clda"] / 2), "a2": abs(B * p["Clda"] / 2)}
    for i, (k, value) in pick.items():
        f = abs(value if value is not None else want_[i]) / abs(slope(i, k))
        tables[i], note[i] = tables[i] * f, round(float(f), 2)
    return est | {
        "static": np.round(new, 6).tolist(), "rates": np.round(rates, 6).tolist(),
        "surfaces": {i: np.round(t, 6).tolist() for i, t in tables.items()},
        "e": p["e"], "notes": [], "basis": "published", "scaled": note,
    }  # fmt: skip


def derivatives(est: dict, cg) -> dict:
    """Slopes of a table about the CG, for comparing."""
    a, b = np.array(est["alpha_deg"]), np.array(est["beta_deg"])
    lon, r = build.longitudinal(est, np.asarray(cg)), est["reference"]
    ok, small = (a >= -2) & (a <= 6), np.abs(b) <= 10
    line = lambda y: float(np.polyfit(np.radians(a[ok]), np.array(y)[ok], 1)[0])
    st, rt = np.array(est["static"]), np.array(est["rates"])
    side = lambda k: float(np.polyfit(np.radians(b[small]), st[ok][:, small, k].mean(0), 1)[0])
    d = np.array(est["delta_deg"])
    i, j, k0 = int(np.argmin(np.abs(d - 10))), int(np.argmin(np.abs(d + 10))), 7
    ctl = lambda s, k: float(np.array(est["surfaces"][s])[k0, [i, j], k] @ [1, -1]) / np.radians(20)
    m = lambda i, k: float(rt[ok][:, i, k].mean())
    del r
    out = {"CLa": line(lon["CL"]), "Cma": line(lon["Cm"]), "CYb": side(1), "Clb": side(3),
           "Cnb": side(5), "CLq": m(1, 2), "Cmq": m(1, 4), "Clp": m(0, 3), "Cnp": m(0, 5),
           "Clr": m(2, 3), "Cnr": m(2, 5)}  # fmt: skip
    if "e" in est["surfaces"]:
        yaw = sum(ctl(i, 5) for i in ("r", "r1", "r2") if i in est["surfaces"])
        out |= {"Cmde": ctl("e", 4), "Clda": 2 * abs(ctl("a1", 3)), "Cndr": -yaw}
    return out


# ------------------------------------------------------------------------------- building
def make(name: str) -> tuple[spec.Spec, dict, dict]:
    """Writes the aircraft into the present hangar. Returns it, its table and the plain estimate."""
    p = PLANES[name]()
    mesh = assemble([(f"{n}.stl", stl(t)) for n, t in p["shape"].items()], "mm", "+z", "+y")
    # The import puts the origin at the nose and halfway up. Hinges and parts have to follow.
    points = np.concatenate([t.reshape(-1, 3) for t in p["shape"].values()])
    shift, middle = points[:, 0].max(), (points[:, 2].min() + points[:, 2].max()) / 2
    index = {n: i for i, n in enumerate(mesh.names)}
    move = lambda v: (round(float(v[0] - shift), 5), float(v[1]),
                      round(float(v[2] - middle), 5))  # fmt: skip
    role = lambda n: p["roles"].get(n, "wheel" if "wheel" in n else "surface")
    bodies = [
        spec.Body(name=n[0].upper() + n[1:], role=role(n), mass=p["mass"][n],
                  hollow="wheel" not in n)
        for n in mesh.names
    ]  # fmt: skip
    host = {"e": "tail", "r": "fin", "r1": "fin left", "r2": "fin right"}
    surfaces = [
        spec.Surface(**q | {"body": index[q["body"]], "wing": index[host.get(q["id"], "wing")],
                            "hinge": tuple(move(v) for v in q["hinge"])})
        for q in p["surfaces"]
    ]  # fmt: skip
    items = [q.model_copy(update={"pos": move(q.pos)}) for q in p["parts"]]
    s = spec.Spec(name=name, title=p["title"], description=p["description"], color=p["color"],
                  bodies=bodies, surfaces=surfaces, parts=items, cruise_speed=p["cruise"],
                  control=spec.Control(**{k: v for k, v in p["control"].items()
                                          if k not in spec.GAINS}),
                  setups=control_setups(p), setup="stabilised")  # fmt: skip
    s = s.model_copy(update={"parts": [*s.parts, *importer.tip_lights(s, mesh)]})
    spec.save(s)
    mesh.save(spec.folder(name) / "mesh.npz")
    # (Published values hold for the whole aircraft, with everything that sticks out.)
    plain = estimate.run(name, parts="published" not in p)

    # The battery, and what is missing to the total weight, put the centre of gravity in place.
    rest = p["total"] - build.total_mass(s, mesh).mass
    if rest < 0:
        raise ValueError(f"{name}: {-1000 * rest:.0f} g too heavy")
    if "balance" in p:
        x_cg = -p["balance"] - shift
    else:
        k = np.array(plain["static"])[:, int(np.argmin(np.abs(plain["beta_deg"])))]
        a = np.array(plain["alpha_deg"])
        ok = (a >= -2) & (a <= 6)
        n = k[:, 2] * np.cos(np.radians(a)) + k[:, 0] * np.sin(np.radians(a))
        r = plain["reference"]
        x_cg = r["point"][0] + r["c"] * np.polyfit(n[ok], k[ok, 4], 1)[0] + p["margin"] * r["c"]
    batt = next(q for q in s.parts if q.kind == "battery")
    m0 = build.total_mass(s, mesh)
    need = (p["total"] * x_cg - m0.mass * m0.center[0] + batt.mass * batt.pos[0]) / (
        batt.mass + rest
    )
    at = (round(float(need), 4), *batt.pos[1:])
    more = {"name": "Wiring, glue, fittings", "mass": round(rest, 4), "size": (0.05, 0.02, 0.02),
            "data": {}, "source": "what is missing to the total weight"}  # fmt: skip
    items = [q.model_copy(update={"pos": at}) if q is batt else q for q in s.parts]
    if rest > 1e-3:
        items.append(importer.new_part("rest", "ballast", more, at))
    s = s.model_copy(update={"parts": items})
    aero = plain
    if "published" in p:
        cg = build.total_mass(s, mesh).center
        aero = published(plain, p["published"] | {"cg": cg})
    spec.save(s)
    (spec.folder(name) / "aero_estimate.json").write_text(json.dumps(aero))
    return s, aero, plain


def control_setups(p: dict) -> list:
    """The built-in controller with this aircraft's values, and for one that can't hover the
    sticks alone."""
    values = {k: v for k, v in p["control"].items() if k in spec.GAINS} | p.get("values", {})
    values = {k: v for k, v in values.items() if k not in setups.WING or v != setups.WING[k][2]}
    out = setups.usual(hovers=bool(p.get("hovers")), both=bool(p.get("hovers")))
    out[0].values = values
    return out


def sources(name: str, s, aero, plain) -> str:
    p, mesh = PLANES[name](), spec.load_mesh(name)
    m = build.total_mass(s, mesh)
    rows = "\n".join(f"| {a} | {b} |" for a, b in p["sources"])
    out = [f"# {p['title']}: where the data come from\n",
           "Written by `tools/make_small_planes.py`.\n", "| What | Source |\n|---|---|",
           rows, ""]  # fmt: skip
    if "inertia" in p:
        got = dict(zip(("Jx", "Jy", "Jz"), np.diag(m.inertia), strict=True))
        out += ["Moments of inertia [kg m²], from our parts and as measured:\n",
                "| | here | measured |\n|---|---|---|",
                *(f"| {k} | {got[k]:.3f} | {v:.3f} |" for k, v in p["inertia"].items()),
                ""]  # fmt: skip
    if "published" in p:
        q = p["published"]
        d, here = derivatives(plain, m.center), derivatives(aero, m.center)
        q = q | {"Cma": q["Cma"] + q["CLa"] * q["arm"] / q["c"]}
        out += ["How good the quick estimate is, on an aircraft with published values (per radian,"
                " about the centre of gravity):\n",
                "| | published | flown here | quick estimate alone |\n|---|---|---|---|",
                *(f"| {k} | {q[k]:.3f} | {here[k]:.3f} | {v:.3f} |" for k, v in d.items()),
                ""]  # fmt: skip
    return "\n".join(out)


def main():
    names = [a for a in sys.argv[1:] if not a.startswith("-")] or list(PLANES)
    old = spec.root()
    with tempfile.TemporaryDirectory() as tmp:
        spec.set_root(tmp)
        spec.SHIPPED = Path(tmp) / "none"  # here they are aircraft like any other
        for name in names:
            s, aero, plain = make(name)
            mesh = spec.load_mesh(name)
            m, r = build.total_mass(s, mesh), build.report(s, mesh)
            print(
                f"== {name}: {m.mass:.3f} kg, CG {m.center.round(4)}, "
                f"J {np.diag(m.inertia).round(4)}"
            )
            print("  ", {k: r.get(k) for k in ("margin", "speeds", "power", "endurance", "ready")})
            print("  ", r["problems"], r["warnings"])
            print("  ", {k: round(v, 3) for k, v in derivatives(aero, m.center).items()})
            text = sources(name, s, aero, plain)
            if "--compare" in sys.argv:
                print(text)
                continue
            to = OUT / name
            to.mkdir(parents=True, exist_ok=True)
            for f in ("aircraft.json", "mesh.npz", "aero_estimate.json"):
                (to / f).write_bytes((spec.folder(name) / f).read_bytes())
            (to / "SOURCES.md").write_text(text)
    spec.set_root(old)


if __name__ == "__main__":
    main()
