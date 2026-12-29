"""Controller designer for quads (docs/concepts/rotors-and-propellers.md, section 6)."""

import dataclasses

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aircraftsim.aircraft import REGISTRY, lookup, quad_x250
from aircraftsim.fdm.types import Command, Environment
from aircraftsim.fdm.vehicle import step
from aircraftsim.hangar import controllers, setups, spec, tuning
from aircraftsim.sources.fdm_source import FDMSource
from aircraftsim.viz.protocol import ControlFrame

KEY = jax.random.PRNGKey(0)


@pytest.fixture(autouse=True)
def hangar(tmp_path, monkeypatch):
    monkeypatch.setattr(spec, "_root", tmp_path / "hangar")


@pytest.fixture(scope="module")
def quad():
    return quad_x250.build()


@pytest.fixture(scope="module")
def built_in():
    return controllers.load("quad_x250")


def _changed(design, **kw):
    return controllers.Design.model_validate(design.model_dump() | kw)


# ---------------------------------------------------------------------------------- files
def test_templates_are_the_built_in_gains(quad, built_in):
    for name, lock in (("quad_x250", None), ("quad_x250_acro", 0.0), ("quad_x250_angle", 1.0)):
        g = controllers.gains(controllers.load(name), quad.gains)
        book = setups.of(name)
        assert setups.lock(book, book.first, True) == lock
        for a, b in zip(jax.tree.leaves(g), jax.tree.leaves(quad.gains), strict=True):
            np.testing.assert_allclose(a, b, rtol=1e-6)
    with pytest.raises(ValueError):
        controllers.save(built_in)
    with pytest.raises(ValueError):
        controllers.delete("quad_x250")


def test_files(built_in):
    d = controllers.create("Sharp & quick")
    assert d.name == "sharp_quick" and controllers.names() == ["sharp_quick"]
    assert controllers.create("Sharp & quick").name == "sharp_quick_2"
    assert controllers.create("quad x250").name == "quad_x250_2"  # never hides a template
    controllers.save(_changed(d, p=(30, 1, 15), d=(0.2, 0, 0)))
    got = controllers.load("sharp_quick")
    assert got.p == (30, 30, 15) and got.d == (0.2, 0.2, 0)  # pitch follows roll
    assert _changed(got, linked=False, p=(30, 25, 15)).p == (30, 25, 15)
    for bad in ({"p": (-1, 0, 0)}, {"tilt": 90}, {"rate_max": (100, 100, 100)}, {"d_tau": 0},
                {"p": (float("nan"), 1, 1)}, {"mode": "sport"}):  # fmt: skip
        with pytest.raises(ValueError):
            _changed(built_in, **bad)
    for bad in ("../x", "_assigned", "nothing"):
        with pytest.raises(KeyError):
            controllers.load(bad)


def test_an_aircraft_uses_shared_values():
    """A setup names its design and holds only what differs from it."""
    d = controllers.create("Mine")
    book = setups.of("quad_x250_acro")
    assert book.first.controller == "quad_x250_acro" and setups.design(book.first).mode == "acro"
    book.setups[0] = book.first.model_copy(update={"controller": "mine", "values": {"p_yaw": 9.0}})
    setups.save("quad_x250_acro", book)
    again = setups.of("quad_x250_acro").first
    assert setups.design(again).p == (*d.p[:2], 9.0)
    controllers.save(_changed(d, p=(20, 20, 13)))  # reaches everybody who uses it
    assert setups.design(again).p == (20, 20, 9)
    with pytest.raises(ValueError, match="still used"):
        controllers.delete("mine")
    book.setups[0] = book.first.model_copy(update={"controller": ""})
    setups.save("quad_x250_acro", book)
    controllers.delete("mine")


# ------------------------------------------------------------------------------- analysis
def _scaled(d, axis, k):
    f = np.where(np.arange(3) // 2 == axis // 2, k, 1.0)  # roll and pitch together
    return _changed(d, p=f * d.p, i=f * d.i, d=f * d.d)


@eqx.filter_jit
def _kick(v, start, seconds=2.0):
    """Body rates after a small disturbance, in Acro mode with the sticks centred."""
    env, s0 = Environment.make(), v.hover_state(500.0)
    s0 = eqx.tree_at(lambda s: s.rb.omega, s0, start)
    cmd = Command.make(throttle=0.0, mode=0.0)
    cmd = eqx.tree_at(lambda c: c.sticks, cmd, jnp.append(jnp.zeros(3), v.hover_throttle()))
    body = lambda s, _: ((s2 := step(v, env, s, cmd, KEY, tuning.DT)[0]), s2.rb.omega)
    return jax.lax.scan(body, s0, None, length=int(seconds / tuning.DT))[1]


@pytest.mark.parametrize("axis", [0, 2])
def test_gain_margin_is_where_the_flight_starts_to_oscillate(quad, built_in, axis):
    """The margin comes from a linearised, cut loop. The flight must agree with it."""
    d = _changed(built_in, d=(0.2, 0.2, 0.0))
    limit = tuning.analyse(d, quad)["loops"][tuning.AXES[axis]]["gain"]
    assert 3 < limit < 100
    for k, settles in ((0.93 * limit, True), (1.07 * limit, False)):
        new = _scaled(d, axis, k)
        v = dataclasses.replace(quad, gains=controllers.gains(new, quad.gains))
        w = np.abs(np.asarray(_kick(v, 0.02 * jnp.eye(3)[axis])))[:, axis]
        early, late = w[24:96].max(), w[-96:].max()
        # Beyond the limit it grows until the motors can't do more: compare with the kick of 0.02.
        assert (late < 0.01 * early) if settles else (late > 0.02), (
            k,
            early,
            late,
        )
        assert tuning.analyse(new, quad)["closed"]["acro"]["stable"] is settles


def test_angle_strength_limit_is_where_the_flight_starts_to_oscillate(quad, built_in):
    lo, hi = 5.0, 60.0
    for _ in range(20):
        k = 0.5 * (lo + hi)
        v = dataclasses.replace(
            quad, gains=controllers.gains(_changed(built_in, level=k), quad.gains)
        )
        stable = tuning._closed(_changed(built_in, level=k), v)["angle"]["stable"]
        lo, hi = (k, hi) if stable else (lo, k)
    assert 10 < lo < 50
    for k, settles in ((0.9 * lo, True), (1.1 * lo, False)):
        d = _changed(built_in, level=k)
        y = np.array(tuning.analyse(d, quad)["responses"]["small"]["tilt"]["y"]) - 10
        early, late = np.abs(y[30:60]).max(), np.abs(y[-30:]).max()
        assert (late < 0.8 * early) if settles else (late > early), (k, early, late)


def test_phase_margin_and_damping_agree_with_the_formula(quad, built_in):
    r = tuning.analyse(_changed(built_in, i=(0, 0, 0)), quad)
    p, tau = 18.0, float(quad.motor_tau)
    w = np.sqrt((np.sqrt(1 + (2 * p * tau) ** 2) - 1) / 2) / tau  # |P / (s (1 + tau s))| = 1
    got = r["loops"]["roll"]
    assert got["crossover"] == pytest.approx(w, rel=0.01)
    lag = np.degrees(np.arctan(w * tau) + 0.5 * tuning.DT * w)
    assert got["phase"] == pytest.approx(90 - lag, abs=0.5)
    assert r["closed"]["acro"]["damping"] == pytest.approx(1 / (2 * np.sqrt(p * tau)), abs=0.02)


def test_responses(quad, built_in):
    r = tuning.analyse(built_in, quad)
    small, full = r["responses"]["small"], r["responses"]["full"]
    assert (
        small["roll"]["goal"] == 60 and full["roll"]["goal"] == 600 and full["tilt"]["goal"] == 45
    )
    for k in ("roll", "pitch", "yaw", "tilt"):
        assert small[k]["y"][-1] == pytest.approx(small[k]["goal"], rel=0.06), k
        assert len(small[k]["t"]) == len(small[k]["y"]) == len(small[k]["high"])
    assert 5 < small["roll"]["overshoot"] < 15 and 0.05 < small["roll"]["rise"] < 0.12
    assert not r["warnings"]


@pytest.mark.parametrize("lag", [0.02, 0.03, 0.05, 0.1])
def test_suggested_values_keep_their_margin(quad, built_in, lag):
    v = dataclasses.replace(quad, motor_tau=jnp.asarray(lag, quad.motor_tau.dtype))
    rise = []
    for q in (0.0, 0.5, 1.0):
        d = tuning.suggest(built_in, v, q)
        r = tuning.analyse(d, v)
        assert r["closed"]["acro"]["stable"] and r["closed"]["angle"]["stable"]
        for a in tuning.AXES:
            assert r["loops"][a]["phase"] > tuning.PHASE - 1
            assert (r["loops"][a]["gain"] or 99) > tuning.GAIN * 0.98
        assert not r["warnings"]
        assert r["responses"]["small"]["roll"]["overshoot"] < 15
        assert d.rate_max == built_in.rate_max and d.tilt == built_in.tilt  # left alone
        rise.append(r["responses"]["small"]["roll"]["rise"])
    assert rise[0] > 1.5 * rise[1] > 2 * rise[2]


def test_suggestion_matches_the_hand_tuned_quad(quad, built_in):
    d = tuning.suggest(built_in, quad, 0.5)
    assert d.p[0] == pytest.approx(18, rel=0.1) and d.i[0] == pytest.approx(18, rel=0.2)
    assert d.level == pytest.approx(7, rel=0.1)


def test_warnings(quad, built_in):
    says = lambda **kw: " ".join(tuning.analyse(_changed(built_in, **kw), quad)["warnings"])
    assert "unstable" in says(p=(1500, 1500, 12))
    assert "ring" in says(p=(120, 120, 12))
    assert "very low" in says(p=(0, 0, 12), i=(0, 0, 20))
    assert "Angle mode" in says(level=40)
    assert "Angle mode" not in says(level=40, mode="acro")


# --------------------------------------------------------------------------------- flying
def test_without_d_the_step_is_unchanged(quad):
    """D set to zero must not even change the rounding, whatever its low-pass is."""
    other = eqx.tree_at(lambda v: v.gains.d_tau, quad, jnp.asarray(0.02))
    env, cmd = Environment.make(), Command.make(roll=0.4, yaw=-0.3, throttle=0.4, mode=0.0)
    a = b = quad.hover_state(50.0)
    go = jax.jit(lambda v, s: step(v, env, s, cmd, KEY, tuning.DT)[0])
    for _ in range(40):
        a, b = go(quad, a), go(other, b)
    np.testing.assert_array_equal(a.rb.omega, b.rb.omega)
    np.testing.assert_array_equal(a.act, b.act)


def test_gradient_with_d(quad):
    env, cmd = Environment.make(), Command.make(roll=0.4, throttle=0.4, mode=1.0)

    def loss(g):
        v = dataclasses.replace(quad, gains=g)
        body = lambda s, _: (step(v, env, s, cmd, KEY, tuning.DT)[0], None)
        s, _ = jax.lax.scan(body, quad.hover_state(50.0), None, length=60)
        return jnp.sum(s.rb.omega**2) + jnp.sum(s.rb.quat[1:] ** 2)

    g = dataclasses.replace(quad.gains, kd=jnp.array([0.3, 0.3, 0.1]))
    grad = jax.jit(jax.grad(loss))(g)
    assert all(np.all(np.isfinite(x)) for x in jax.tree.leaves(grad))
    assert float(jnp.abs(grad.kd[0])) > 0 and float(jnp.abs(grad.d_tau)) > 0


def test_new_values_in_flight_need_no_compiling():
    src = FDMSource(REGISTRY["quad_x250"])
    src.reset("air")
    full = ControlFrame(sticks=[1.0, 0, 0, 0.3], mode=0, aux=[0, 0, 1, 0])
    for _ in range(20):
        f = src.step(full, 1 / 60)
    assert np.degrees(f["omega"][0]) == pytest.approx(600, rel=0.1)
    compiled = src._step._cache_size()
    slow = {f"rate_max_{a}": 300.0 for a in ("roll", "pitch", "yaw")}
    two = [spec.Setup(id="slow", title="Slow", values=slow),
           spec.Setup(id="angle", title="Angle", controller="quad_x250_angle")]  # fmt: skip
    src.set_book(setups.Book(two, "slow"), "slow")
    for _ in range(30):
        f = src.step(full, 1 / 60)
    assert np.degrees(f["omega"][0]) == pytest.approx(300, rel=0.05)
    src.fly_setup("angle")  # locked: the switch is ignored
    for _ in range(60):
        f = src.step(full, 1 / 60)
    assert f["controls"]["mode"] == 1.0
    assert np.degrees(f["euler"][0]) == pytest.approx(45, abs=4)
    assert src._step._cache_size() == compiled == 1


def test_locked_quads_still_ignore_the_switch():
    src = FDMSource(lookup("quad_x250_acro"))
    src.reset("air")
    f = src.step(ControlFrame(sticks=[0, 0, 0, 0.3], mode=1, aux=[0, 0, 1, 0]), 1 / 60)
    assert f["controls"]["mode"] == 0.0
