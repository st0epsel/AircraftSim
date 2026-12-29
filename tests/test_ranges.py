"""Laminar drag correction and the uncertainty of the aerodynamics (hangar/estimate.py, ranges.py,
docs/concepts/aircraft-editor.md, section 5)."""

from __future__ import annotations

import json
import shutil

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aircraftsim.aircraft import lookup
from aircraftsim.hangar import build, estimate, ranges, spec
from aircraftsim.hangar.tunnel.fit import fit

NAME = "ultra_stick"
LIMIT = {k: {"low": lo, "high": hi, "sources": []} for k, lo, hi in
         (("lift", 0.8, 1.1), ("drag", 0.7, 1.4))}  # fmt: skip


@pytest.fixture(scope="module")
def aero():
    return spec.load_aero(NAME, "estimate")


def straight(aero):
    return np.array(aero["static"])[:, len(aero["beta_deg"]) // 2]


# ----------------------------------------------------------------------- laminar drag
def test_laminar_change_of_one_section():
    a = estimate.POLAR_ALPHA
    lift = np.clip(0.11 * a, -1.1, 1.1) * np.where(np.abs(a) > 11, 0.6, 1.0)  # falls again
    free = np.stack([lift, 0.010 + 0.01 * lift**2, 0 * a])[None]
    rough = np.stack([0.95 * lift, 0.018 + 0.01 * (0.95 * lift) ** 2, 0 * a])[None]
    at = np.radians(np.array([0.0, 4.0, 9.0, 9.7, 14.0]))[:, None]
    d = estimate.laminar_change(free, rough, at, np.zeros(1), np.ones(1))[:, 0]
    np.testing.assert_allclose(d[:2], -0.008, atol=2e-4)  # at the same lift, not the same angle
    assert -0.008 < d[2] < -0.002 and abs(d[3]) < 0.005 and d[4] == 0  # none in the stall


def test_laminar_change_of_a_wing(tmp_path):
    """Less drag along the attached range. In the stall only the fin is still attached."""
    pytest.importorskip("aerosandbox")
    before = spec.root()  # a name of its own: a shipped one leads to the shipped folder
    shutil.copytree(spec.folder(NAME), tmp_path / "mine")
    spec.set_root(tmp_path)
    try:
        est = estimate.run("mine")
    finally:
        spec.set_root(before)
    a, d = np.array(est["alpha_deg"]), np.array(est["laminar"])
    assert np.all((d[(a >= -2) & (a <= 6)] < -0.002) & (d[(a >= -2) & (a <= 6)] > -0.02))
    assert np.all(d <= 0) and np.abs(d[np.abs(a) >= 20]).max() < 0.0025


def tunnel_table(aero, laminar):
    rows = zip(aero["alpha_deg"], straight(aero), strict=True)
    points = [{"alpha": x, "beta": 0.0, "deflect": [], "k": k.tolist(), "speed": 14.0}
              for x, k in rows if -8 <= x <= 12]  # fmt: skip
    return fit(aero | {"laminar": laminar}, points)


def test_the_correction_stays_apart(aero):
    n = len(aero["alpha_deg"])
    t = tunnel_table(aero, [-0.004] * n)
    assert t["laminar"] == [-0.004] * n
    np.testing.assert_allclose(straight(t), straight(aero), atol=1e-4)  # as computed
    np.testing.assert_allclose(straight(build.with_laminar(t))[:, 0], straight(t)[:, 0] - 0.004)
    assert build.with_laminar(aero | {"laminar": [1.0] * n})["static"] == aero["static"]
    old = {k: v for k, v in t.items() if k != "laminar"}
    assert build.with_laminar(old) is old


def test_the_switch_decides_what_is_flown(aero, monkeypatch):
    t = tunnel_table(aero, [-0.004] * len(aero["alpha_deg"]))
    monkeypatch.setattr(build.store, "load_aero", lambda name, s: t if s == "tunnel" else aero)
    s = spec.load(NAME).model_copy(update={"aero": "tunnel"})
    on, off = build.table(s), build.table(s.model_copy(update={"laminar": False}))
    np.testing.assert_allclose(straight(on)[:, 0], straight(off)[:, 0] - 0.004)
    assert off["static"] == t["static"]
    worst = build.table(s.model_copy(update={"fly_as": "pessimistic"}))
    assert straight(worst)[:, 2].max() < straight(on)[:, 2].max()


# ------------------------------------------------------------------------- uncertainty
def test_stretching_moves_the_stall_and_nothing_else(aero):
    a, k = np.array(aero["alpha_deg"]), straight(aero)
    low = straight(ranges.changed(aero, LIMIT, -1.0))
    high = straight(ranges.changed(aero, LIMIT, 1.0))
    assert low[:, 2].max() == pytest.approx(0.8 * k[:, 2].max(), rel=0.03)
    assert high[:, 2].max() == pytest.approx(1.1 * k[:, 2].max(), rel=0.03)
    slope = lambda t: np.polyfit(a[(a >= -4) & (a <= 4)], t[(a >= -4) & (a <= 4), 2], 1)[0]
    assert slope(low) == pytest.approx(slope(k), rel=0.05)
    i = int(np.argmin(np.abs(k[:, 2])))  # hardly any lift: only the sections' drag
    assert low[i, 0] == pytest.approx(1.4 * k[i, 0], rel=0.03)
    assert high[i, 0] == pytest.approx(0.7 * k[i, 0], rel=0.03)
    assert ranges.changed(aero, LIMIT, 0.0) is aero


def test_the_sources_add_like_a_right_angle():
    t = ranges._together([ranges._source("a", 0.97, 1.03), ranges._source("b", 0.96, 1.2)])
    assert t["low"] == pytest.approx(0.95) and t["high"] == pytest.approx(1.2022, abs=1e-3)
    assert ranges._other("x", 1.2) == {"name": "x", "low": 1.0, "high": 1.2}


def test_limits_know_their_sources(aero, tmp_path):
    before = spec.root()
    spec.set_root(tmp_path)
    try:
        t = tunnel_table(aero, [0.0] * len(aero["alpha_deg"]))
        folder = tmp_path / "x/cfd"
        folder.mkdir(parents=True)
        (tmp_path / "x/aero_estimate.json").write_text(json.dumps(aero))
        p = {"half a4 b0": {"k": [0.04, 0, 0.7, 0, 0, 0], "settled": True, "grid": "a"},
             "half a10 b0": {"k": [0.1, 0, 5.0, 0, 0, 0], "settled": False, "spread": 0.1,
                             "grid": "a"}}  # fmt: skip
        (folder / "sweep.json").write_text(json.dumps({"points": p}))
        fine = {"medium half a4 b0": {"k": [0.036, 0, 0.7, 0, 0, 0], "grid": "b"}}
        (folder / "tests.json").write_text(json.dumps({"points": fine}))
        r = ranges.limits("x", t, True)
        assert [s["name"] for s in r["lift"]["sources"]] == [
            "Measured airfoils", "Quick estimate", "Points that didn't settle"]  # fmt: skip
        assert r["drag"]["sources"][-1] == {"name": "Another mesh", "low": 0.9, "high": 1.0}
        assert r["lift"]["low"] < 1 <= r["lift"]["high"]
        plain = ranges.limits("x", aero, True)
        assert [s["name"] for s in plain["drag"]["sources"]] == ["Measured airfoils"]
    finally:
        spec.set_root(before)


def test_without_the_benchmark_file(monkeypatch, tmp_path):
    """The aircraft must show up and fly all the same."""
    monkeypatch.setattr(ranges, "BENCHMARK", tmp_path / "none.json")
    ranges.benchmark.cache_clear()
    try:
        r = build.report(spec.load(NAME), spec.load_mesh(NAME))
        assert r["ready"] and r["ranges"]["drag"] == {"low": 1.0, "high": 1.0, "sources": []}
    finally:
        ranges.benchmark.cache_clear()


def test_fly_as_and_report(aero):
    s, mesh = spec.load(NAME), spec.load_mesh(NAME)
    r = build.report(s, mesh)
    stall, glide = r["ranges"]["stall"], r["ranges"]["glide"]
    assert stall[0] >= r["speeds"]["stall"] >= stall[1] and stall[0] > stall[1]
    now = r["mass"] * 9.80665 / r["trim"]["drag"]
    assert glide[0] < 0.98 * now and glide[1] == pytest.approx(now, rel=0.02)  # drag: 1.0 to 1.14
    worst = build.report(s.model_copy(update={"fly_as": "pessimistic"}), mesh)
    assert worst["speeds"]["stall"] == pytest.approx(stall[0], rel=1e-6)
    assert worst["ranges"]["stall"] == pytest.approx(stall)  # the range itself stays


def test_random_aircraft_for_training():
    v = lookup(NAME).build(False)
    bound = ranges.bounds(LIMIT)
    keys = jax.random.split(jax.random.key(0), 64)
    many = jax.vmap(lambda k: ranges.sample(v, k, bound))(keys)
    j = v.aero.static.shape[1] // 2
    top = np.asarray(many.aero.static[:, :, j, 2].max(1) / v.aero.static[:, j, 2].max())
    assert np.all((top > 0.75) & (top < 1.13)) and top.std() > 0.03 and 0.3 < (top < 1).mean() < 0.7
    assert np.all(np.isfinite(many.aero.static))
    same = ranges.sample(v, keys[3], bound).aero.static
    np.testing.assert_allclose(same, many.aero.static[3], rtol=1e-5)
    exact = ranges.sample(v, keys[0], jnp.ones((2, 2))).aero.static
    np.testing.assert_allclose(exact, v.aero.static, atol=2e-5)
    g = jax.grad(lambda b: jnp.sum(ranges.sample(v, keys[0], b).aero.static ** 2))(bound)
    assert np.all(np.isfinite(g)) and eqx.tree_equal(
        jax.tree.structure(v), jax.tree.structure(ranges.sample(v, keys[0], bound)))  # fmt: skip
