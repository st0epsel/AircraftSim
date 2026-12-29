"""From wind-tunnel points to an aerodynamic table (format as in ``estimate``).

The quick estimate has the right shape almost everywhere, so it isn't replaced but corrected: the
fit spreads the *differences* between tunnel and estimate smoothly over the table. That needs few
points and keeps rate derivatives and surface tables, which the tunnel can't measure."""

from __future__ import annotations

import numpy as np

from .base import Flow

ODD = np.array([1, -1, 1, -1, 1, -1.0])  # what a mirrored aircraft does with the coefficients
UNSETTLED = 0.3  # weight of a point whose flow kept changing


def smooth(grid: np.ndarray, x, y, w, stiff: float = 0.02) -> np.ndarray:
    """Values on ``grid`` close to the points, with little curvature, constant beyond them."""
    x, y, w = (np.asarray(v, float) for v in (x, y, w))
    i = np.clip(np.searchsorted(grid, x) - 1, 0, len(grid) - 2)
    t = (x - grid[i]) / (grid[i + 1] - grid[i])
    a = np.zeros((len(x), len(grid)))
    a[np.arange(len(x)), i], a[np.arange(len(x)), i + 1] = 1 - t, t
    bend = np.diff(np.eye(len(grid)), 2, axis=0)
    left = a.T @ (w[:, None] * a) + stiff * bend.T @ bend
    out = np.linalg.solve(left, a.T @ (w[:, None] * y))
    lo, hi = np.searchsorted(grid, x.min()), np.searchsorted(grid, x.max(), "right") - 1
    out[:lo], out[hi + 1 :] = out[lo], out[hi]
    return out


def _at(table: np.ndarray, grids: list, where: list[float]) -> np.ndarray:
    """Linear interpolation of a table over its first axes, constant beyond its ends."""
    for g, x in zip(grids, where, strict=True):
        x = np.clip(x, g[0], g[-1])
        i = int(np.clip(np.searchsorted(g, x) - 1, 0, len(g) - 2))
        t = (x - g[i]) / (g[i + 1] - g[i])
        table = (1 - t) * table[i] + t * table[i + 1]
    return table


def split_speeds(points: list[dict]) -> tuple[float | None, list[dict], dict[float, list[dict]]]:
    """The main speed (the one with most angles of attack), its points, and the straight ones at
    each other speed. The way back from the stall is only for looking at."""
    points = [p for p in points if not p.get("down")]
    plain = [p for p in points if not p["beta"] and not p["deflect"]]
    count: dict[float | None, int] = {}
    for p in plain or points:
        count[p.get("speed")] = count.get(p.get("speed"), 0) + 1
    main = max(count, key=lambda v: count[v])
    others: dict[float, list[dict]] = {}
    for p in plain:
        if p.get("speed") != main:
            others.setdefault(p["speed"], []).append(p)
    return main, [p for p in points if p.get("speed") == main], others


def _by_speed(est, base, a, main, others) -> dict | None:
    """What changes with the speed: lift, drag and moments over the angle of attack, compared with
    the main speed. Friction and separation depend on it; the rest hardly."""
    rows = {main: np.zeros((len(a), 6))}
    for v, points in others.items():
        if len(points) < 2:
            continue
        x = [p["alpha"] for p in points]
        off = np.array([np.array(p["k"]) - _at(base, [a], [p["alpha"]]) for p in points])
        weights = [1.0 if p.get("settled", True) else UNSETTLED for p in points]
        rows[v] = smooth(a, x, off, weights)
        if est["symmetric"]:
            rows[v][:, 1::2] = 0.0
    if len(rows) < 2:
        return None
    speeds = sorted(rows)
    return {"speeds": speeds, "change": np.round([rows[v] for v in speeds], 6).tolist()}


def fit(est: dict, points: list[dict]) -> dict:
    main, points, others = split_speeds(points)
    a = np.array(est["alpha_deg"], float)
    b = np.array(est["beta_deg"], float)
    d = np.array(est["delta_deg"], float)
    static, rates = np.array(est["static"]), np.array(est["rates"])
    j0 = int(np.argmin(np.abs(b)))
    k = lambda p: np.array(p["k"])
    weight = lambda p: 1.0 if p.get("settled", True) else UNSETTLED

    # --- angle of attack
    straight = [p for p in points if not p["beta"] and not p["deflect"]]
    if est["symmetric"]:  # points of the half model only; the other mesh is a little different
        straight = [p for p in straight if p.get("half", True)] or straight
    x = [p["alpha"] for p in straight]
    off = np.array([k(p) - _at(static[:, j0], [a], [p["alpha"]]) for p in straight])
    along = smooth(a, x, off, [weight(p) for p in straight])
    if est["symmetric"]:
        along[:, 1::2] = 0.0
    new = static + along[:, None]

    # --- sideslip: what is still missing there
    side = [p for p in points if p["beta"] and not p["deflect"]]
    if side:
        full = [p for p in points if not p["beta"] and not p["deflect"] and not p.get("half", 1)]
        betas = sorted({p["beta"] for p in side})
        rows = {}
        for beta in betas:
            row = []
            for p in sorted((p for p in side if p["beta"] == beta), key=lambda p: p["alpha"]):
                # against the full model at beta = 0, where there is one: same mesh
                same = next((q for q in full if q["alpha"] == p["alpha"]), None)
                shift = k(same) - _at(new[:, j0], [a], [p["alpha"]]) if same else 0.0
                row.append((p["alpha"], k(p) - shift - _at(new, [a, b], [p["alpha"], beta])))
            rows[beta] = row
        for j, beta in enumerate(b):
            sign, size = (1.0, beta) if beta in betas or beta > 0 else (-1.0, -beta)
            if not est["symmetric"]:
                sign, size = 1.0, beta
            known = [0.0, *[x for x in betas if x * (size or 1) > 0]]
            known.sort()
            for i, alpha in enumerate(a):
                values = []
                for x in known:
                    if x == 0.0:
                        values.append(np.zeros(6))
                        continue
                    al = [r[0] for r in rows[x]]
                    values.append(
                        [np.interp(alpha, al, [r[1][c] for r in rows[x]]) for c in range(6)]
                    )
                e = np.array([np.interp(size, known, [v[c] for v in values]) for c in range(6)])
                new[i, j] += e * (ODD if sign < 0 else 1.0)

    by_speed = _by_speed(est, new[:, j0], a, main, others)

    # --- damping: proportional to the lift slope of the real wing
    use = (a >= -4) & (a <= 6)
    slope = lambda t: np.polyfit(a[use], t[use, j0, 2], 1)[0]
    ratio = float(np.clip(slope(new) / max(slope(static), 1e-6), 0.5, 1.5))
    rates = rates * ratio

    # --- control surfaces
    surfaces = {i: np.array(t) for i, t in est["surfaces"].items()}
    factors = _surfaces(est, surfaces, points, new[:, j0], a, d)

    unsettled = [p for p in points if not p.get("settled", True)]
    notes = []
    if unsettled:
        lowest = min((p["alpha"] for p in unsettled if not p["beta"]), default=None)
        where = f", from {lowest:g}° angle of attack" if lowest is not None else ""
        notes.append(
            f"{len(unsettled)} of {len(points)} wind-tunnel points didn't settle{where}: "
            "their values are averages."
        )
    mine = [{"alpha": p["alpha"], "k": p["k"], "settled": p.get("settled", True)}
            | ({"speed": p["speed"]} if "speed" in p else {})
            for p in sorted(sum(others.values(), straight), key=lambda p: p["alpha"])]  # fmt: skip
    return est | {
        "source": "tunnel",
        "static": np.round(new, 6).tolist(),
        "rates": np.round(rates, 6).tolist(),
        "surfaces": {i: np.round(t, 6).tolist() for i, t in surfaces.items()},
        "notes": notes,
        "points": mine,
        "factors": factors,
        "slope_ratio": round(ratio, 3),
        "speed": main,
        "by_speed": by_speed,
    }


def fit_body(points: list[dict], ref: dict) -> dict | None:
    """Table of an aircraft without a wing: force and moment over the whole sphere of directions,
    between the points as a smooth surface through all of them. None: too few points yet.

    ``body``: [force x, y, z over q S, moments over q S c] in body axes, over angle of attack and
    sideslip. ``drag_area``: the drag from the front, the side and the top [m²], to compare."""
    from scipy.interpolate import RBFInterpolator

    if len(points) < 6:
        return None
    a = np.radians([p["alpha"] for p in points])
    k = np.array([p["k"] for p in points])
    move = Flow(1.0, np.degrees(a), np.array([p["beta"] for p in points])).motion.T
    # From stability axes and three reference lengths to body axes and one.
    ca, sa, scale = np.cos(a), np.sin(a), ref["b"] / ref["c"]
    x, z = -k[:, 0] * ca + k[:, 2] * sa, -k[:, 0] * sa - k[:, 2] * ca
    y = np.stack([x, k[:, 1], z, k[:, 3] * scale, k[:, 4], k[:, 5] * scale], 1)
    if all(p.get("half") or not p["beta"] or p["beta"] > 0 for p in points):  # one side only
        far = np.array([bool(p["beta"]) for p in points])
        move = np.concatenate([move, move[far] * [1, -1, 1]])
        y = np.concatenate([y, y[far] * [1, -1, 1, -1, 1, -1]])
    _, first = np.unique(move.round(3), axis=0, return_index=True)
    move, y = move[first], y[first]
    if np.linalg.svd(move - move.mean(0), compute_uv=False)[-1] < 0.3:  # all in one plane
        return None
    through = RBFInterpolator(move, y, kernel="cubic", degree=1, smoothing=1e-4)
    al, be = np.arange(-180.0, 181.0, 15.0), np.arange(-90.0, 91.0, 15.0)
    aa, bb = np.meshgrid(al, be, indexing="ij")
    table = through(Flow(1.0, aa.ravel(), bb.ravel()).motion.T).reshape(len(al), len(be), 6)
    seen = np.eye(3)
    drag = [-float(through(d[None])[0, :3] @ d) * ref["S"] for d in seen]
    return {
        "drag_area": [round(x, 6) for x in drag],
        "body": {"S": ref["S"], "c": ref["c"], "point": list(ref["point"]),
                 "alpha_deg": al.tolist(), "beta_deg": be.tolist(),
                 "table": np.round(table, 6).tolist(), "points": len(points)},
    }  # fmt: skip


def _surfaces(est, tables, points, base, a, d) -> dict:
    """Correct the surface tables in place; returns the factors [force, moment] per surface."""
    runs = {}
    for p in (p for p in points if p["deflect"]):
        ids = tuple(i for i, _ in p["deflect"])
        if any(i not in tables for i in ids):
            continue
        # The same model without deflection. A full model's odd coefficients are zero there.
        half = p.get("half", True)
        same = [q for q in points if not q["deflect"] and not q["beta"]
                and q["alpha"] == p["alpha"] and q.get("half", True) == half]  # fmt: skip
        ref = np.array(same[0]["k"]) if same else _at(base, [a], [p["alpha"]])
        if est["symmetric"]:
            ref = ref * np.array([1, 0, 1, 0, 1, 0])
        want = sum(_at(tables[i], [a, d], [p["alpha"], x]) for i, x in p["deflect"])
        runs.setdefault(ids, []).append(
            (p["alpha"], p["deflect"][0][1], np.array(p["k"]) - ref, want)
        )

    factors = {}
    partner = {i: _partner(tables, i) for i in tables}
    for ids in [ids for ids, rows in runs.items() if len(rows) >= 4]:  # full tables
        i, rows = ids[0], runs[ids]
        alphas, deltas = sorted({r[0] for r in rows}), sorted({r[1] for r in rows} | {0.0})
        e = np.zeros((len(alphas), len(deltas), 6))
        for alpha, delta, got, want in rows:
            e[alphas.index(alpha), deltas.index(delta)] = got - want
        grids = [np.array(alphas, float), np.array(deltas, float)]
        change = [[_at(e, grids, [x, y]) for y in d] for x in a]
        total = lambda k: sum(r[k] * np.sign(r[1]) for r in rows)  # noqa: B023
        factors[i] = _pair(total(2), total(3))
        tables[i] = tables[i] + np.array(change)
        if partner[i]:
            j, turn = partner[i]
            tables[j], factors[j] = tables[i][:, ::turn] * ODD, factors[i]
    for ids, rows in runs.items():  # one run: two factors for the whole table
        if len(rows) >= 4 or any(i in factors for i in ids):
            continue
        _, _, got, want = rows[0]
        kf, km = _pair(got, want)
        scale = np.full(6, kf)
        scale[5 if _fin(want) else 4] = km
        for i in ids:
            tables[i] = tables[i] * scale
            factors[i] = [kf, km]
    return factors


def _fin(effect: np.ndarray) -> bool:
    return abs(effect[1]) > abs(effect[2])


def _pair(got: np.ndarray, want: np.ndarray) -> list[float]:
    """Measured over expected effect: force and moment."""
    force, moment = (1, 5) if _fin(want) else (2, 4)
    return [round(_ratio(got[k], want[k]), 3) for k in (force, moment)]


def _partner(tables: dict, i: str) -> tuple[str, int] | None:
    """The mirrored surface: in a symmetric estimate its table is the exact mirror image. With -1
    if that holds for the opposite deflection: twin rudders both move to the same side."""
    for turn in (1, -1):
        for j, t in tables.items():
            if j != i and np.abs(t - tables[i][:, ::turn] * ODD).max() < 1e-5:
                return j, turn
    return None


def _ratio(got: float, want: float) -> float:
    return float(np.clip(got / want, 0.2, 1.6)) if abs(want) > 1e-6 else 1.0
