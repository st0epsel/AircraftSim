"""How wrong the aerodynamics may be, where that comes from, and flying at either end of it
(docs/concepts/aircraft-editor.md, section 5).

Two numbers are uncertain enough to matter: the highest lift, which sets the stall, and the drag
of the sections. Each gets a factor with a lower and an upper end. The sources are independent, so
their widths add like the sides of a right angle.

``sample`` draws a random aircraft within these limits for training."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from . import spec as store

FLY = {"expected": 0.0, "pessimistic": -1.0, "optimistic": 1.0}
CD, CL, CM = 0, 2, 4
BENCHMARK = Path(__file__).parent / "benchmark.json"  # written by tools/airfoil_benchmark.py


@lru_cache(maxsize=1)
def benchmark() -> dict:
    """Without the file the aircraft still flies; one source of the uncertainty is missing."""
    try:
        return json.loads(BENCHMARK.read_text(encoding="utf-8"))["models"]
    except (OSError, ValueError, KeyError):
        return {}


# ------------------------------------------------------------------------------- limits
def _source(name: str, low: float, high: float) -> dict:
    """Factors on what the table says: ``low`` <= 1 <= ``high``."""
    return {"name": name, "low": round(min(low, 1.0), 3), "high": round(max(high, 1.0), 3)}


def _together(sources: list[dict]) -> dict:
    down = float(np.sqrt(sum((1 - s["low"]) ** 2 for s in sources)))
    up = float(np.sqrt(sum((s["high"] - 1) ** 2 for s in sources)))
    return {"low": round(max(0.5, 1 - down), 3), "high": round(1 + up, 3), "sources": sources}


def _straight(aero: dict) -> np.ndarray:
    return np.array(aero["static"])[:, int(np.argmin(np.abs(aero["beta_deg"])))]


def limits(name: str, aero: dict, laminar: bool) -> dict:
    """``{"lift": {low, high, sources}, "drag": ...}`` for the table ``aero`` that is flown."""
    tunnel = aero["source"] == "tunnel"
    kind = "estimate" if not tunnel else "tunnel_laminar" if laminar else "tunnel"
    out = {"lift": [], "drag": []}
    if known := benchmark().get(kind):
        reynolds = aero.get("speed", 15.0) * aero["reference"]["c"] / 1.46e-5
        near = min(known["reynolds"], key=lambda r: abs(np.log(r["re"] / reynolds)))
        for k in out:
            mean, spread = near[k]
            out[k].append(_source("Measured airfoils", mean - spread, mean + spread))
    if tunnel and "static" in (est := store.load_aero(name, "estimate") or {}):
        a, b = _straight(aero), _straight(est)
        out["lift"].append(_other("Quick estimate", b[:, CL].max() / a[:, CL].max()))
        low = [i for i, x in enumerate(aero["alpha_deg"]) if 0 <= x <= 6]
        out["drag"].append(_other("Quick estimate", np.mean(b[low, CD]) / np.mean(a[low, CD])))
    if tunnel:
        _from_points(name, aero, out)
    return {k: _together(v) for k, v in out.items()}


def _other(name: str, ratio: float) -> dict:
    """Another method that says something else: the truth may lie on that side."""
    return _source(name, ratio, ratio)


def _from_points(name: str, aero: dict, out: dict):
    top = max((p["k"][CL] for p in aero.get("points", [])), default=0.0)
    try:
        cfd = store.folder(name) / "cfd"
        points = json.loads((cfd / "sweep.json").read_text(encoding="utf-8"))["points"]
    except (OSError, ValueError, KeyError):
        points = {}
    swing = [p["spread"] for p in points.values()
             if "k" in p and not p.get("settled", True) and p["k"][CL] > 0.85 * top]  # fmt: skip
    if swing and top:
        s = max(swing) / top
        out["lift"].append(_source("Points that didn't settle", 1 - s, 1 + s))
    try:
        tests = json.loads((cfd / "tests.json").read_text(encoding="utf-8"))["points"]
    except (OSError, ValueError, KeyError):
        return
    lift, drag = [], []
    for key, p in tests.items():  # the same point on another mesh
        q = points.get(key.partition(" ")[2])
        if q and "k" in q and "k" in p and q.get("grid") != p.get("grid"):
            drag.append(p["k"][CD] / q["k"][CD])
            if q["k"][CL] > 0.85 * top:
                lift.append(p["k"][CL] / q["k"][CL])
    for k, ratios in (("lift", lift), ("drag", drag)):
        if ratios:
            out[k].append(_source("Another mesh", min(ratios), max(ratios)))


# -------------------------------------------------------------------------------- change
def stretch(static, alpha, lift, drag, pi_e_ar):
    """The static table (na, nb, 6) with ``lift`` times the highest lift and ``drag`` times the
    sections' drag. The lift curve is stretched about zero lift, which keeps its slope: the stall
    comes later or earlier, and nothing changes far from it. Works on traced values."""
    mid = static[:, static.shape[1] // 2, CL]
    use = (alpha > jnp.radians(-4.5)) & (alpha < jnp.radians(6.5))
    n = jnp.sum(use)
    x, y = jnp.sum(use * alpha) / n, jnp.sum(use * mid) / n
    slope = jnp.sum(use * (alpha - x) * (mid - y)) / jnp.sum(use * (alpha - x) ** 2)
    zero = x - y / slope
    there = zero + (alpha - zero) / lift

    def at(points):
        column = lambda c: jnp.interp(points, alpha, c)
        return jax.vmap(jax.vmap(column, 1, 1), 2, 2)(static)

    new, none = at(there), at(jnp.atleast_1d(zero))
    induced = lambda cl: cl * cl / pi_e_ar
    cl = lift * new[..., CL]
    cm = none[..., CM] + lift * (new[..., CM] - none[..., CM])
    # Only the sections' drag is uncertain. That of the lift follows from the lift.
    cd = induced(cl) + drag * (new[..., CD] - induced(new[..., CL]))
    return static.at[..., CL].set(cl).at[..., CM].set(cm).at[..., CD].set(cd)


def factors(limit: dict, where: float) -> tuple[float, float]:
    """Lift and drag factor: -1 the worst end, 0 as expected, 1 the best."""
    side = lambda k, u: 1 + (limit[k]["high"] - 1) * max(u, 0) + (limit[k]["low"] - 1) * max(-u, 0)
    return side("lift", where), side("drag", -where)


def changed(aero: dict, limit: dict, where: float) -> dict:
    if not where:
        return aero
    r = aero["reference"]
    lift, drag = factors(limit, where)
    new = stretch(jnp.asarray(aero["static"], float), jnp.radians(jnp.array(aero["alpha_deg"])),
                  lift, drag, np.pi * aero["e"] * r["b"] ** 2 / r["S"])  # fmt: skip
    return aero | {"static": np.asarray(new, float).tolist()}


def bounds(limit: dict) -> jax.Array:
    """((lift low, high), (drag low, high)) for ``sample``."""
    return jnp.array([[limit[k]["low"], limit[k]["high"]] for k in ("lift", "drag")])


def sample(vehicle, key: jax.Array, bound: jax.Array):
    """A random aircraft within the limits, for training. Lift and drag are drawn independently;
    half of them lie on either side of what is expected. Pure: works under ``vmap`` over keys.

        bound = ranges.bounds(ranges.limits(name, aero, laminar))
        many = jax.vmap(lambda k: ranges.sample(vehicle, k, bound))(jax.random.split(key, 100))
    """
    import equinox as eqx

    u = jax.random.uniform(key, (2,), minval=-1.0, maxval=1.0)
    f = 1 + jnp.where(u > 0, (bound[:, 1] - 1) * u, (1 - bound[:, 0]) * u)
    a = vehicle.aero
    new = stretch(a.static, a.alpha_grid, f[0], f[1], jnp.pi * a.e * a.b**2 / a.S)
    return eqx.tree_at(lambda v: v.aero.static, vehicle, new)
