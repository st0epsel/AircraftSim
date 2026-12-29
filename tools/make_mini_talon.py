"""An X-UAV Mini Talon for the hangar, from the model in ArduPilot's collection of simulator models.

    uv run python tools/make_mini_talon.py FOLDER_WITH_THE_DAE_FILES [--hangar DIR]

The files are in https://github.com/ArduPilot/SITL_Models, Gazebo/models/mini_talon_vtail/meshes.
They state no licence, so neither they nor the result belong in this repository.

Wing, tail and fuselage of that model aren't closed. They are made anew here: cut into sections,
the outermost line of each kept (that leaves out spars, servo bays and the inside), and closed
bodies put through these lines. The right half is the mirrored left one."""

from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from make_flying_wing_stl import loft, outline, stl
from make_small_planes import camera, find, part

from aircraftsim.hangar import build, estimate, importer, spec
from aircraftsim.hangar.stl import assemble

NS = {"c": "http://www.collada.org/2005/11/COLLADASchema"}
FLIP = np.array([1, -1, -1])  # their axes (x forward, y left, z up) to ours
#: Hinged parts: place and angles in model.sdf, left side.
HINGED = {
    "left_aileron": ((-0.107, 0.371, 0.0174), (0, 0, 0)),
    "left_ruddervator": ((-0.365, 0.077, 0.045), (45, -10, 6)),
}
ROOT = 0.075  # [m] the wing's section here goes on through the fuselage


# ------------------------------------------------------------------------------- reading
def read(path: Path) -> np.ndarray:
    """Triangles (n, 3, 3) [m] of a COLLADA file, with the placements of its nodes."""
    r = ET.parse(path).getroot()
    unit = float(r.find("c:asset/c:unit", NS).get("meter", 1))
    shapes = {}
    for g in r.findall("c:library_geometries/c:geometry", NS):
        m = g.find("c:mesh", NS)
        at = m.find("c:vertices/c:input[@semantic='POSITION']", NS).get("source")[1:]
        src = next(s for s in m.findall("c:source", NS) if s.get("id") == at)
        pos = np.array(src.find("c:float_array", NS).text.split(), float).reshape(-1, 3)
        tri = []
        for p in m.findall("c:triangles", NS):
            inputs = p.findall("c:input", NS)
            step = max(int(i.get("offset")) for i in inputs) + 1
            k = next(int(i.get("offset")) for i in inputs if i.get("semantic") == "VERTEX")
            idx = np.array(p.find("c:p", NS).text.split(), int).reshape(-1, step)[:, k]
            tri.append(pos[idx.reshape(-1, 3)])
        shapes[g.get("id")] = np.concatenate(tri) if tri else np.zeros((0, 3, 3))
    out = []

    def walk(node, m):
        for t in node.findall("c:matrix", NS):
            m = m @ np.array(t.text.split(), float).reshape(4, 4)
        for t in node.findall("c:instance_geometry", NS):
            out.append(shapes[t.get("url")[1:]] @ m[:3, :3].T + m[:3, 3])
        for t in node.findall("c:node", NS):
            walk(t, m)

    for node in r.findall("c:library_visual_scenes/c:visual_scene/c:node", NS):
        walk(node, np.eye(4))
    return np.concatenate(out) * unit


def placed(tri, at, angles) -> np.ndarray:
    (cr, cp, cy), (sr, sp, sy) = np.cos(np.radians(angles)), np.sin(np.radians(angles))
    z = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    y = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    x = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    return tri @ (z @ y @ x).T + np.array(at)


# ------------------------------------------------------------------------------ sections
def cut(tri, axis: int, value: float) -> np.ndarray:
    """Points of a section, dense along its lines: (n, 2) in the two other axes."""
    d = tri[:, :, axis] - value - 1e-7
    out = []
    for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):  # corner i alone on its side
        s = (d[:, i] * d[:, j] < 0) & (d[:, i] * d[:, k] < 0)
        if s.any():
            t, e = tri[s], d[s]
            f = lambda b, t=t, e=e, i=i: (
                t[:, i] + (t[:, b] - t[:, i]) * (e[:, i] / (e[:, i] - e[:, b]))[:, None]
            )
            p, q = f(j), f(k)
            u = np.linspace(0, 1, 25)[:, None, None]
            out.append((p + (q - p) * u).reshape(-1, 3))
    p = np.concatenate(out) if out else np.zeros((0, 3))
    return np.delete(p, axis, axis=1)


def _left(a, b, c) -> bool:
    return (b[0] - a[0]) * (c[1] - a[1]) >= (b[1] - a[1]) * (c[0] - a[0])


def upper_hull(p: np.ndarray) -> np.ndarray:
    """The upper convex line over points (n, 2), by their first coordinate."""
    line = []
    for q in p[np.lexsort((-p[:, 1], p[:, 0]))]:
        while len(line) > 1 and _left(line[-2], line[-1], q):
            line.pop()
        if not line or q[0] > line[-1][0]:
            line.append(q)
    return np.array(line)


def foil(p: np.ndarray, blunt: float, n: int = 34):
    """A section's outer line from points (x forward, height): x from the front, upper, lower."""
    front, back = p[:, 0].max(), p[:, 0].min()
    x = front - (front - back) * 0.5 * (1 - np.cos(np.linspace(0, np.pi, n)))
    top, low = upper_hull(p), upper_hull(p * [1, -1])
    up, lo = np.interp(x, *top.T), -np.interp(x, *low.T)
    miss = np.maximum(blunt * np.linspace(0, 1, n) ** 2 - (up - lo), 0) / 2
    return x, up + miss, lo - miss


def lifting(tri, axis_at, blunt: float, place) -> np.ndarray:
    rows = []
    for s, where in axis_at:
        x, up, lo = foil(cut(tri, 1, s), blunt)
        rows.append(place(outline(x, up, lo), where))
    return loft(rows)


def fuselage(tri) -> np.ndarray:
    """Through outlines across x: at each height the outermost point counts."""
    t = 0.5 * (1 - np.cos(np.linspace(0, np.pi, 40)))
    lo, hi = tri[..., 0].min(), tri[..., 0].max()
    at = np.r_[lo + 0.0005, np.arange(lo + 0.008, hi - 0.03, 0.011),
               hi - np.array([0.025, 0.018, 0.012, 0.007, 0.004, 0.002, 0.0008])]  # fmt: skip
    rows = []
    for x in at:
        p = np.abs(cut(tri, 0, x) * [1, 0]) + cut(tri, 0, x) * [0, 1]
        z = p[:, 1].min() + np.ptp(p[:, 1]) * t
        # The widest point near each height; heights without any lie between their neighbours.
        edge = np.r_[z[0] - 1e-3, (z[1:] + z[:-1]) / 2, z[-1] + 1e-3]
        k = np.digitize(p[:, 1], edge) - 1
        w = np.array([p[k == i, 0].max() if (k == i).any() else np.nan for i in range(len(z))])
        ok = ~np.isnan(w)
        w = np.maximum(np.interp(z, z[ok], w[ok]), 0.0015)
        ring = np.concatenate([np.stack([w, z], 1), np.stack([-w, z], 1)[::-1]])
        rows.append(np.column_stack([np.full(len(ring), x), ring]))
    return loft(rows)


def shape(folder: Path) -> tuple[dict, dict]:
    """Closed bodies in our axes, and the hinge lines (left side)."""
    get = lambda n: read(folder / f"mini_talon_{n}.dae")
    wing = np.concatenate([get("left_wing"), placed(get("left_aileron"), *HINGED["left_aileron"])])
    tail, rudder = get("left_tail"), placed(get("left_ruddervator"), *HINGED["left_ruddervator"])
    hull = np.concatenate([get("fuselage"), get("forward_deck")])
    hull = hull[(np.ptp(hull[..., 1], axis=1) > 0) | (np.abs(hull[..., 1]).max(1) > 0.002)]

    tip = wing[..., 1].max()
    ys = np.r_[ROOT, np.arange(0.11, 0.50, 0.04), 0.52, 0.55, 0.575, 0.595, 0.61, 0.62, 0.628,
               0.634, tip - 0.0012]  # fmt: skip
    flat = lambda o, y: np.stack([o[:, 0], np.full(len(o), y), o[:, 1]], 1)
    half = [(y, y) for y in ys]
    whole = [(y, -w) for y, w in half[::-1]] + [(ROOT, 0.0)] + half
    out = {"wing": lifting(wing, whole, 0.0012, flat)}

    # The tail in its own plane: s along its span, 45 degrees up. Their hinged part sits there
    # with its trailing edge 1.2 mm too low. Only its length is used; its height comes from the
    # tail's own trailing edge beside it.
    c = np.sqrt(0.5)
    plane = lambda t: np.stack(
        [t[..., 0], c * (t[..., 1] + t[..., 2]), c * (t[..., 2] - t[..., 1])], -1
    )
    own, rudder = plane(tail), plane(rudder)
    beside = cut(own, 1, rudder[..., 1].max() + 0.004)
    rear = beside[np.argmin(beside[:, 0]), 1]
    p = rudder.reshape(-1, 3)
    back = [(cut(rudder, 1, e)[:, 0].min(), e, rear)
            for e in np.linspace(p[:, 1].min() + 0.002, p[:, 1].max() - 0.002, 30)]  # fmt: skip
    line = np.array(back)
    line[0] += (line[0] - line[1]) * 6  # on into the fuselage
    strip = np.stack([line[:-1], line[1:], line[1:] + [0, 0, 2e-4]], 1)
    own = np.concatenate([own, strip])
    a, b = own[..., 1].min(), own[..., 1].max()
    s = np.r_[a + 0.012, np.linspace(a + 0.03, b - 0.03, 12), b - np.array([0.02, 0.012, 0.006,
                                                                          0.002])]  # fmt: skip
    for side, sign in (("left", 1), ("right", -1)):
        up = lambda o, at, sign=sign: np.stack(
            [o[:, 0], sign * c * (at - o[:, 1]), c * (at + o[:, 1])], 1
        )
        out[f"tail {side}"] = lifting(own, [(v, v) for v in s], 0.0012, up)
    out["fuselage"] = fuselage(hull)
    out = {n: t * FLIP for n, t in out.items()}

    # Hinge lines: where the hinged part's front edge is, in the middle of the section.
    lines = {}
    ail = placed(get("left_aileron"), *HINGED["left_aileron"])
    for name, tri, host in (("aileron", ail, wing), ("ruddervator", rudder, own)):
        p = tri.reshape(-1, 3)
        ends = []
        for e in (np.percentile(p[:, 1], 0.5) + 0.004, p[:, 1].max() - 0.004):
            x = cut(tri, 1, e)[:, 0].max()
            xs, u, w = foil(cut(host, 1, e), 0.0)
            ends.append([x, e, np.interp(-x, -xs, (u + w) / 2)])
        ends = np.array(ends)
        d = (ends[1] - ends[0]) / (ends[1, 1] - ends[0, 1])
        ends = np.array([ends[0] - 0.004 * d, ends[1] + 0.004 * d])
        if name == "ruddervator":
            ends = np.stack([ends[:, 0], c * (ends[:, 1] - ends[:, 2]),
                             c * (ends[:, 1] + ends[:, 2])], 1)  # fmt: skip
        lines[name] = ends * FLIP
    return out, lines


# ------------------------------------------------------------------------------ aircraft
MASS = "https://mapping-mozzie.readthedocs.io/en/latest/parts/airframe/"
SOURCES = """# X-UAV Mini Talon: where the data come from

Written by `tools/make_mini_talon.py`.

| What | Source |
|---|---|
| Shape | CAD model by Alessandro Bacchini (grabcad.com/library/mini-talon-x-uav-1), from \
ArduPilot's SITL_Models, Gazebo/models/mini_talon_vtail. No licence stated: for your own use |
| Closed bodies | made anew from sections of that model |
| Weights of the airframe, 564 g | {mass}: wings and tail 244 g, fuselage 124 g, spars 102 g, \
wood 72 g, hardware 14 g, wheel 8 g (not modelled, its weight is in the fuselage) |
| Equipment | our choice within what ardupilot.org and readymaderc.com list: 2814 motor of about \
1000 Kv, 8x6 propeller, 40 A, 4S 5000 mAh, four 9 to 12 g servos |
| Total weight | their range: 1.45 to 1.9 kg |
| Centre of gravity | {cg} |
| Travel of the control surfaces | our own choice, no source states it |
| Aerodynamics | the program's own quick estimate and wind tunnel |
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("folder", type=Path)
    ap.add_argument("--hangar", type=Path)
    ap.add_argument("--margin", type=float, default=0.12, help="static margin, share of the chord")
    a = ap.parse_args()
    if a.hangar:
        spec.set_root(a.hangar)
    bodies, lines = shape(a.folder)
    mesh = assemble([(f"{n}.stl", stl(t)) for n, t in bodies.items()], "mm", "+z", "+y")
    front = max(t[..., 0].max() for t in bodies.values())
    index = {n: i for i, n in enumerate(mesh.names)}
    move = lambda v: tuple(round(float(x), 5) for x in np.array(v, float) - [front, 0, 0])
    # Half of spars and wood is in the wing, the rest in the fuselage.
    mass = {"wing": 0.210 + 0.087, "tail left": 0.017, "tail right": 0.017,
            "fuselage": 0.124 + 0.087 + 0.022}  # fmt: skip
    role = {"wing": "wing", "fuselage": "fuselage"}
    parts = [
        spec.Body(name=n.capitalize(), role=role.get(n, "tail"), mass=mass[n], hollow=True)
        for n in mesh.names
    ]
    surfaces = []
    for key, name, host, more in (
        ("a", "Aileron", "wing", {"roll": 1.0}),
        ("v", "Ruddervator", "tail", {"pitch": 1.0, "yaw": 1.0}),
    ):
        line = lines["aileron" if key == "a" else "ruddervator"]
        for k, side in ((1, "left"), (2, "right")):
            h = line if side == "left" else line * [1, -1, 1]
            surfaces.append(spec.Surface(
                id=f"{key}{k}", name=f"{name} {side}",
                wing=index[host if host == "wing" else f"tail {side}"],
                hinge=(move(h[0]), move(h[1])), speed=400, up=25, down=25, **more))  # fmt: skip
    at = lambda x, y, z: move((x, y, z))
    servo = "ES08MA"
    items = [
        part("motor", "motor", "AT2814 KV1050", at(-0.405, 0, 0.03),
             propeller=importer.new_propeller(find("propellers", "8x6"))),
        part("esc", "esc", "40A", at(-0.30, 0, 0.03)),
        part("battery", "battery", "4S 5000", at(0.12, 0, 0.03)),
        part("rx", "receiver", "with antennas", at(-0.15, 0, 0.03)),
        part("s1", "servo", servo, at(-0.05, -0.37, -0.026)),
        part("s2", "servo", servo, at(-0.05, 0.37, -0.026)),
        part("s3", "servo", servo, at(-0.31, -0.06, -0.035)),
        part("s4", "servo", servo, at(-0.31, 0.06, -0.035)),
        camera("fpv", "19 mm", at(0.40, 0, 0.0)),
        importer.new_part("rest", "ballast", {
            "name": "Autopilot, GPS, wiring, glue", "mass": 0.15, "size": (0.08, 0.04, 0.02),
            "data": {}, "source": "own guess, so that the total is within the usual range"},
            at(0.0, 0, 0.03)),
    ]  # fmt: skip
    s = spec.Spec(
        name="mini_talon", title="X-UAV Mini Talon", color="#e9e6dc",
        description="V-tail with a pusher propeller, 1.3 m: flown for long distances with camera.",
        bodies=parts, surfaces=surfaces, parts=items, cruise_speed=16.0)  # fmt: skip
    row = spec.Experiment
    s = s.model_copy(update={
        "parts": [*s.parts, *importer.tip_lights(s, mesh)],
        "experiments": spec.Experiments(rows=[  # ten points; the default set has more
            row(alpha=[-4, 0, 4, 8, 10, 12, 14]),
            row(alpha=[4], deflect={"v1": -10, "v2": -10}),
            row(alpha=[4], deflect={"a1": 10, "a2": 10}),
            row(alpha=[4], beta=[10]),
        ]),
    })  # fmt: skip
    spec.save(s)
    mesh.save(spec.folder(s.name) / "mesh.npz")
    est = estimate.run(s.name)

    k = np.array(est["static"])[:, int(np.argmin(np.abs(est["beta_deg"])))]
    al, r = np.array(est["alpha_deg"]), est["reference"]
    ok = (al >= -2) & (al <= 6)
    n = k[:, 2] * np.cos(np.radians(al)) + k[:, 0] * np.sin(np.radians(al))
    neutral = r["point"][0] + r["c"] * np.polyfit(n[ok], k[ok, 4], 1)[0]
    x_cg = neutral + a.margin * r["c"]
    batt = next(q for q in s.parts if q.kind == "battery")
    m = build.total_mass(s, mesh)
    x = batt.pos[0] + (x_cg - m.center[0]) * m.mass / batt.mass
    batt2 = batt.model_copy(update={"pos": (round(float(x), 4), *batt.pos[1:])})
    s = s.model_copy(update={"parts": [batt2 if q is batt else q for q in s.parts]})
    spec.save(s)
    m = build.total_mass(s, mesh)
    lead = bodies["wing"][np.abs(bodies["wing"][..., 1]).max(1) < 0.1][..., 0].max() - front
    where = (f"{1000 * (lead - m.center[0]):.0f} mm behind the wing's leading edge, "
             f"{100 * a.margin:.0f} % of the chord ahead of the estimated neutral point "
             f"({1000 * (lead - neutral):.0f} mm). A shop (readymaderc.com) says 55 mm and that "
             "the figure on the box may be wrong")  # fmt: skip
    (spec.folder(s.name) / "SOURCES.md").write_text(SOURCES.format(mass=MASS, cg=where))
    print(f"S {r['S']:.3f} m2, b {r['b']:.3f}, c {r['c']:.3f}; {m.mass:.3f} kg, CG {where}")
    print(f"battery at {batt2.pos[0] + front:+.3f} m (fuselage from -0.40 to {front:.2f})")
    print(json.dumps(build.report(s, mesh), default=str)[:900])


if __name__ == "__main__":
    main()
