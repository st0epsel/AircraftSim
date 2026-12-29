"""Write the built-in flying wing as STL, for testing the aircraft editor and the wind tunnel.

    uv run python tools/make_flying_wing_stl.py [folder]

The shape is the one of aircraft/data/flying_wing.json: wing, two elevons, winglets and pod, each
a closed body in its own file, in mm with z forward, y up (like the SolidWorks export of the real
model). The elevons can be deflected; the wind-tunnel validation uses that."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

SPEC = Path(__file__).parents[1] / "src/aircraftsim/aircraft/data/flying_wing.json"
GAP = 0.004  # slit between wing and elevon, as a share of the chord


def airfoil(n: int = 40) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """x, upper and lower side of the section, trailing edge slightly blunt."""
    import aerosandbox as asb

    x = 0.5 * (1 - np.cos(np.linspace(0, np.pi, n)))
    a = asb.Airfoil("sd7037")
    t = np.maximum(a.local_thickness(x), 0.006 * x)
    c = a.local_camber(x)
    return x, c + t / 2, c - t / 2


def loft(sections: list[np.ndarray]) -> np.ndarray:
    """Closed body through outlines with equally many points: lower side from the back to the
    front, then the upper side back again. Returns (n, 3, 3) triangles."""
    tri = []
    n = len(sections[0])
    for p, q in zip(sections[:-1], sections[1:], strict=True):
        for i in range(n):
            j = (i + 1) % n
            tri += [[p[i], q[i], q[j]], [p[i], q[j], p[j]]]
    for s, flip in ((sections[0], False), (sections[-1], True)):
        for i in range(n // 2 - 1):  # strips between the two sides, the caps are thin
            a, b, c, d = s[i], s[i + 1], s[n - 2 - i], s[n - 1 - i]
            t = [[a, b, c], [a, c, d]]
            tri += [x[::-1] for x in t] if flip else t
    tri = np.array(tri)
    sides = np.linalg.norm(tri - np.roll(tri, 1, axis=1), axis=2)
    tri = tri[sides.min(1) > 1e-7]  # where points of two outlines coincide
    volume = np.einsum("ij,ij->", tri[:, 0], np.cross(tri[:, 1], tri[:, 2]))
    return tri if volume > 0 else tri[:, ::-1]


def outline(x, up, lo) -> np.ndarray:
    return np.concatenate([np.stack([x[::-1], lo[::-1]], 1), np.stack([x, up], 1)])


def geometry(elevons=(0.0, 0.0), n_span: int = 24) -> dict[str, np.ndarray]:
    """Bodies in editor-like axes (x forward from the root leading edge, y right, z down) [m].
    ``elevons``: left and right deflection [deg], trailing edge down."""
    g = json.loads(SPEC.read_text())["geometry"]
    b, cr, ct = g["span"], g["root_chord"], g["tip_chord"]
    tl, td = np.tan(np.radians(g["sweep_le_deg"])), np.tan(np.radians(g["dihedral_deg"]))
    x, up, lo = airfoil()
    h, y0 = g["elevon_hinge"], g["elevon_y0"]

    def place(o, y):
        """Section outline (x aft, z up, in chords) at the span station y."""
        s = abs(y) / (b / 2)
        c = cr + (ct - cr) * s
        t = np.radians(g["incidence_root_deg"] * (1 - s) + g["incidence_tip_deg"] * s)
        px, pz = c * o[:, 0], c * o[:, 1]
        aft, z = px * np.cos(t) + pz * np.sin(t), pz * np.cos(t) - px * np.sin(t)
        return np.stack([-(abs(y) * tl + aft), np.full(len(o), y), -(abs(y) * td + z)], 1)

    full = outline(x, up, lo)
    # the wing in front of the elevon: everything behind the hinge folded onto its rear face
    u1, l1 = np.interp(h, x, up), np.interp(h, x, lo)
    k = x > h
    w = np.linspace(0, 1, k.sum() + 1)[1:]
    mid = (u1 + l1) / 2
    xf, uf, lf = x.copy(), up.copy(), lo.copy()
    xf[k], uf[k], lf[k] = h, u1 + (mid - u1) * w * 0.999, l1 + (mid - l1) * w * 0.999
    front = outline(xf, uf, lf)
    xe = np.linspace(h + GAP, 1, 14)
    rear = outline(xe, np.interp(xe, x, up), np.interp(xe, x, lo))

    outer = np.linspace(b / 2, y0, n_span)
    inner = np.linspace(y0, -y0, 9)
    wing = (
        [place(front, y) for y in outer] + [place(full, y) for y in inner]
        + [place(front, -y) for y in outer[::-1]]
    )  # fmt: skip
    out = {"wing": loft(wing)}
    for name, side, deg in (("elevon left", -1, elevons[0]), ("elevon right", 1, elevons[1])):
        ys = np.linspace(y0 + 0.002, b / 2 - 0.002, n_span)
        tri = loft([place(rear, side * y) for y in ys])
        if deg:
            axis = [place(np.array([[h, mid]]), side * y)[0] for y in (ys[0], ys[-1])]
            tri = rotate(tri, axis[0], axis[1] - axis[0], deg if side > 0 else -deg)
        out[name] = tri
    wl = g["winglet"]
    xt, zt = b / 2 * tl, b / 2 * td
    flat = 0.04 * np.sqrt(np.maximum(x * (1 - x), 0)) + 0.004
    for name, side in (("winglet left", -1), ("winglet right", 1)):
        rows = []
        for s in np.linspace(0, 1, 9):
            c = wl["root_chord"] + (wl["tip_chord"] - wl["root_chord"]) * s
            o = outline(x, flat, -flat)
            y = side * (b / 2 + 0.006) + c * o[:, 1]
            aft = xt + wl["sweep_x"] * s + c * o[:, 0]
            rows.append(np.stack([-aft, y, np.full(len(o), -(zt + wl["height"] * s))], 1))
        out[name] = loft(rows)
    rows, th = [], np.linspace(0, 2 * np.pi, 33)[:-1]
    px, pr = np.array(g["pod"]).T
    for s in np.linspace(px[0], px[-1], 40):
        r = max(float(np.interp(s, px, pr)), 0.002)
        rows.append(np.stack([np.full(32, -s), r * np.cos(th), 0.015 + r * np.sin(th)], 1))
    out["pod"] = loft(rows)
    return out


def rotate(tri, point, axis, deg):
    """Turn right-handed about a line."""
    u, t = axis / np.linalg.norm(axis), np.radians(deg)
    p = tri - point
    r = p * np.cos(t) + np.cross(u, p) * np.sin(t) + (p @ u)[..., None] * u * (1 - np.cos(t))
    return r + point


def stl(tri: np.ndarray) -> bytes:
    """Binary STL in mm, z forward, y up."""
    p = np.stack([-tri[..., 1], -tri[..., 2], tri[..., 0]], -1) * 1000.0
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
    rec = np.zeros(len(p), dtype=[("v", "<f4", (4, 3)), ("a", "<u2")])
    rec["v"][:, 0], rec["v"][:, 1:] = n, p
    return b"\0" * 80 + len(p).to_bytes(4, "little") + rec.tobytes()


def main():
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "hangar/_test_wing")
    folder.mkdir(parents=True, exist_ok=True)
    for name, tri in geometry().items():
        (folder / f"{name}.stl").write_bytes(stl(tri))
        print(f"{folder / name}.stl: {len(tri)} triangles")


if __name__ == "__main__":
    main()
