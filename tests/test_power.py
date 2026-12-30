"""Battery, ESC and motors (docs/concepts/electric-power.md)."""

import dataclasses

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aircraftsim.aircraft import quad_x250
from aircraftsim.fdm.power import Battery, ElectricDrive, LinearDrive, RotorSupply, motor_lag
from aircraftsim.fdm.types import Command, Environment
from aircraftsim.fdm.vehicle import substeps

K = 60 / (2 * np.pi * 1000)  # 1000 rpm/V


def drive(battery=None, n=1, **kw):
    one = lambda v: jnp.full((n,), v)
    p = dict(
        pos=jnp.zeros((n, 3)), axis=jnp.tile(jnp.array([1.0, 0, 0]), (n, 1)), spin=one(1.0),
        D=one(0.254), CT=jnp.tile(jnp.array([0.1, -0.06, -0.1]), (n, 1)),
        CQ=jnp.tile(jnp.array([0.006, 0.003, -0.015]), (n, 1)), K=one(K), R=one(0.08),
        i0=one(0.6), I_max=one(40.0), J_rotor=one(8e-5), I_aux=jnp.asarray(0.2),
        V_const=jnp.asarray(11.1), battery=battery,
    )  # fmt: skip
    return ElectricDrive(**{**p, **kw})


def run(d, throttle, seconds, dt=0.002, x0=None, va=0.0):
    x0 = (
        jnp.concatenate([jnp.zeros(d.n_motors), jnp.ones(d.battery is not None)])
        if x0 is None
        else x0
    )

    def body(x, _):
        x_dot, tp, _, info = d.dynamics(x, jnp.full(d.n_motors, va), throttle, 1.225)
        return x + dt * x_dot, (tp, info)

    return jax.lax.scan(body, x0, None, length=int(seconds / dt))


def test_charge_balance():
    b = Battery.make(cells=3, capacity=2.2, R=0.03)
    x, (_, info) = run(drive(b), 0.7, 20.0)
    used = float(jnp.sum(info["battery"][:, 2])) * 0.002  # [A s]
    assert 1 - float(x[-1]) == pytest.approx(used / (3600 * 2.2), rel=0.01)  # float32


@pytest.mark.parametrize("r_batt", [0.005, 0.03])
@pytest.mark.parametrize("u", [0.0, 0.3, 1.0])
def test_voltage_sags_and_power_balances(r_batt, u):
    """V = V_oc - R I, and what the battery delivers is what the motors take plus the losses."""
    b = Battery.make(cells=4, capacity=3.0, R=r_batt)
    d = drive(b, n=4, R=jnp.full(4, 0.04), I_max=jnp.full(4, 60.0))
    x = jnp.array([0.0, 300.0, 900.0, 1400.0, 0.9])
    v, i, total = d.supply(x, jnp.asarray(u))
    assert float(v) == pytest.approx(float(b.open_voltage(x[-1]) - r_batt * total), abs=2e-3)
    used = float(jnp.sum(i * (d.K * x[:4] + d.R * i)))
    assert float(v) * (float(total) - 0.2) == pytest.approx(used, rel=1e-3, abs=1e-3)


@pytest.mark.parametrize("r_batt", [0.05, 0.3])
def test_cutoff_holds_the_voltage(r_batt):
    """Motors far too strong for the battery: the ESC takes back only as much as is needed. (A
    simple iteration for the voltage would diverge here.)"""
    b = Battery.make(cells=4, capacity=1.5, R=r_batt)
    d = drive(b, n=4, R=jnp.full(4, 0.04), I_max=jnp.full(4, 60.0))
    v, i, total = d.supply(jnp.array([500.0, 500.0, 900.0, 900.0, 0.9]), jnp.asarray(1.0))
    assert 13.1 < float(v) < 13.6  # 4 x 3.3 V
    assert float(total) == pytest.approx((float(b.open_voltage(0.9)) - 13.2) / r_batt, rel=0.1)


def test_esc_limits_the_current_and_lets_the_propeller_windmill():
    d = drive(I_max=jnp.array([15.0]))
    _, i, _ = d.supply(jnp.array([0.0]), jnp.asarray(1.0))  # stalled motor: 139 A without a limit
    assert 14.0 < float(i[0]) <= 15.0
    x, (tp, info) = run(d, 0.0, 3.0, va=20.0)
    assert float(info["motor_current"][-1, 0]) < 0.05
    assert float(x[0]) > 100.0 and float(tp[-1, 0]) < 0.0  # turns, and brakes the aircraft


def test_cutoff_takes_the_throttle_back():
    b = Battery.make(cells=3, capacity=2.2, R=0.03)
    d = drive(b)
    thrust = [
        float(run(d, 1.0, 2.0, x0=jnp.array([600.0, s]))[1][0][-1, 0]) for s in (1.0, 0.5, 0.0)
    ]
    assert thrust[0] > thrust[1] > 5 * max(thrust[2], 0.0)


def test_endless_and_missing_battery():
    b = Battery.make(cells=3, capacity=2.2, R=0.03, drain=0.0)
    x, (_, info) = run(drive(b), 0.8, 5.0)
    assert float(x[-1]) == 1.0
    assert float(info["battery"][-1, 1]) < 12.4  # still sags
    d = drive()
    assert d.n_states == 1
    v, _, _ = d.supply(jnp.array([500.0]), jnp.asarray(0.8))
    assert float(v) == pytest.approx(11.1)


def test_gradients_and_vmap():
    b = Battery.make(cells=3, capacity=2.2, R=0.03)

    def thrust(d, u):
        return jnp.mean(run(d, u, 0.5)[1][0])

    g, gu = eqx.filter_grad(lambda p: thrust(*p))((drive(b, n=2), jnp.asarray(0.6)))
    leaves = [x for x in jax.tree.leaves((g, gu)) if x is not None]
    assert all(np.all(np.isfinite(x)) for x in leaves)
    h = 2e-3
    fd = (thrust(drive(b, n=2), 0.6 + h) - thrust(drive(b, n=2), 0.6 - h)) / (2 * h)
    assert float(gu) == pytest.approx(float(fd), rel=0.02)
    many = jax.vmap(lambda u: thrust(drive(b), u))(jnp.linspace(0, 1, 5))
    assert np.all(np.diff(np.asarray(many)) > 0)


# ---------------------------------------------------------------------------------- quads
def supply(charge_drain=1.0):
    return RotorSupply(
        battery=Battery.make(cells=4, capacity=1.3, R=0.02, drain=charge_drain),
        K=jnp.asarray(60 / (2 * np.pi * 2400)), R=jnp.asarray(0.08), i0=jnp.asarray(1.0),
        I_max=jnp.asarray(40.0), I_aux=jnp.asarray(0.3),
    )  # fmt: skip


def fly_quad(v, throttle, seconds, charge=1.0):
    s = v.hover_state(50.0)
    if v.supply is not None:
        s = eqx.tree_at(lambda s_: s_.ext, s, jnp.array([charge]))
    cmd = Command.make(throttle=throttle, mode=1.0)
    n = int(seconds * 480)
    return jax.jit(
        lambda s_: substeps(v, Environment.make(), s_, cmd, jax.random.PRNGKey(0), 1 / 480, n)
    )(s)


def test_quad_battery_limits_full_throttle():
    v = quad_x250.build()
    vb = eqx.tree_at(lambda q: q.supply, v, supply(), is_leaf=lambda x: x is None)
    free, full, low = (
        float(fly_quad(q, 1.0, 0.5, c)[1]["thrust"]) for q, c in ((v, 1.0), (vb, 1.0), (vb, 0.15))
    )
    assert low < full <= free * 1.001
    hover = float(v.hover_throttle())
    s, out = fly_quad(vb, hover, 2.0)
    assert float(out["thrust"]) == pytest.approx(0.6 * 9.80665, rel=0.02)
    amps = float(out["battery"][2])
    assert 1 - float(s.ext[0]) == pytest.approx(amps * 2 / 3600 / 1.3, rel=0.03)


def test_motor_lag_of_a_five_inch_quad():
    k_q = 0.016 * 3.5 * 0.6 * 9.80665 / 4 / 2800**2
    tau = float(motor_lag(60 / (2 * np.pi * 2400), 0.06, 7e-6, k_q, 1500.0))
    assert tau == pytest.approx(0.024, abs=0.003)
    assert float(motor_lag(60 / (2 * np.pi * 900), 0.12, 1.2e-4, 3e-7, 600.0)) > 2 * tau


def test_simple_thrust_is_linear_in_the_throttle():
    one = lambda *v: jnp.array(v)
    d = LinearDrive(
        pos=jnp.zeros((2, 3)), axis=jnp.tile(jnp.array([1.0, 0, 0]), (2, 1)),
        T0=one(1.0, 0.0), T1=one(9.0, 4.0), tau=one(0.05, 0.05), D=one(0.2, 0.0),
    )  # fmt: skip
    end = lambda u, va=0.0: run(d, u, 1.0, va=va)[1][0][-1]
    np.testing.assert_allclose(end(0.0), [1, 0], atol=1e-4)
    np.testing.assert_allclose(end(0.25), [3, 1], atol=1e-4)
    np.testing.assert_allclose(end(1.0, va=30.0), [9, 4], atol=1e-4)
    f = dataclasses.replace(d, fade=one(1 / 60, 0.0))  # the first one loses thrust with speed
    np.testing.assert_allclose(run(f, 1.0, 1.0, va=30.0)[1][0][-1], [4.5, 4], atol=0.01)
    np.testing.assert_allclose(run(f, 1.0, 1.0, va=90.0)[1][0][-1], [0, 4], atol=0.01)
    slow = run(d, 1.0, 0.05)[1][0][-1]  # after one time constant: 63 %
    np.testing.assert_allclose(slow, [1 + 8 * 0.632, 4 * 0.632], rtol=0.03)
    g = eqx.filter_grad(lambda d: jnp.sum(run(d, 0.5, 1.0)[1][0][-1]))(d)
    np.testing.assert_allclose(g.T1, [0.5, 0.5], atol=1e-3)
    many = jax.vmap(end)(jnp.linspace(0, 1, 3))
    np.testing.assert_allclose(many[:, 0], [1, 5, 9], atol=1e-3)


def test_gradients_when_the_propeller_turns_the_motor():
    """In fast flight with little throttle no current flows: exactly 0 in float32."""
    from aircraftsim.aircraft import lookup

    drive = lookup("aerosonde").build().prop
    x, va = jnp.array([519.0, 0.9]), jnp.array([24.0])
    assert float(drive.supply(x, jnp.array([0.3]))[1][0]) == 0.0
    f = lambda x, u: jnp.sum(drive.dynamics(x, va, u, jnp.float32(1.2))[0])
    for g in jax.grad(f, argnums=(0, 1))(x, jnp.array([0.3])):
        assert jnp.isfinite(g).all()
