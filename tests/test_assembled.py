"""Aircraft from the editor in the differentiable core (docs/concepts/aircraft-editor.md)."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aircraftsim.aircraft import flying_wing
from aircraftsim.fdm.interp import interp1d_cubic, interp2d_cubic
from aircraftsim.fdm.models.assembled import AssembledAircraft, PlateBody, SweepAero
from aircraftsim.fdm.power import Battery, ElectricDrive
from aircraftsim.fdm.rigid_body import RigidBodyState
from aircraftsim.fdm.trim import trim_fixed_wing
from aircraftsim.fdm.types import Command, Environment
from aircraftsim.fdm.vehicle import air_data, step, substeps

DEG = np.pi / 180
f = lambda x: jnp.asarray(x, dtype=jnp.result_type(float))


def test_interp2d_cubic():
    xp, yp = f([0.0, 0.5, 2.0, 2.5, 4.0]), f([-1.0, 0.0, 0.2, 1.0])
    fp = f(np.random.default_rng(0).normal(size=(5, 4, 2)))
    for i, x in enumerate(xp):
        for j, y in enumerate(yp):
            np.testing.assert_allclose(interp2d_cubic(x, y, xp, yp, fp), fp[i, j], atol=1e-5)
    # along a grid line it is the 1D scheme, also outside the grid (clamped)
    for x in (-1.0, 0.1, 0.7, 2.2, 3.9, 9.0):
        want = interp1d_cubic(f(x), xp, fp[:, 2])
        np.testing.assert_allclose(interp2d_cubic(f(x), yp[2], xp, yp, fp), want, atol=1e-5)
    # the slope is continuous across the nodes
    d = jax.jacfwd(lambda x, y: interp2d_cubic(x, y, xp, yp, fp), (0, 1))
    for x, y in ((0.5, 0.1), (2.0, 0.7), (1.0, 0.2)):
        lo, hi = d(f(x - 1e-4), f(y - 1e-4)), d(f(x + 1e-4), f(y + 1e-4))
        np.testing.assert_allclose(np.asarray(lo), np.asarray(hi), atol=0.03)


def twin(battery=None, shift=0.0):
    """The built-in flying wing, its derivatives sampled into tables and its motor as a drive.
    ``shift`` moves the point the tables are about, without changing the aircraft."""
    w = flying_wing.build()
    a, p = w.aero, w.prop
    alphas, betas = f(np.arange(-10, 22.1, 1.0) * DEG), f(np.arange(-20, 20.1, 5.0) * DEG)
    env = Environment.make()

    def coeff(alpha, beta, omega, act):
        """Coefficients at the CG in still air, moments then about the shifted point."""
        ca, cb = jnp.cos(alpha), jnp.cos(beta)
        v = 14.0 * jnp.stack([ca * cb, jnp.sin(beta), jnp.sin(alpha) * cb])
        rb = RigidBodyState(f([0, 0, -500.0]), v, f([1.0, 0, 0, 0]), jnp.zeros(3))
        cd, cy, cl, cll, cm, cn = a.coefficients(air_data(rb, env, jnp.zeros(3)), omega, act)
        sa = jnp.sin(alpha)
        force = jnp.stack([-cd * ca + cl * sa, cy, -cd * sa - cl * ca])
        m = jnp.stack([a.b * cll, a.c * cm, a.b * cn]) - jnp.cross(f([shift, 0, 0]), force)
        return jnp.stack([cd, cy, cl, m[0] / a.b, m[1] / a.c, m[2] / a.b])

    z3, z4 = jnp.zeros(3), jnp.zeros(4)
    static = jax.vmap(lambda x: jax.vmap(lambda y: coeff(x, y, z3, z4))(betas))(alphas)
    hat = 2 * jnp.sqrt(14.0**2 + 0.25) / jnp.stack([a.b, a.c, a.b])
    rates = jax.vmap(lambda x: jax.jacfwd(lambda o: coeff(x, 0.0, o, z4))(z3).T * hat[:, None])(
        alphas
    )
    deltas = f(np.array([-30.0, -15, 0, 15, 30]) * DEG)

    def surface(k):
        def one(x, d):
            act = w.unmix_surfaces(jnp.zeros(2).at[k].set(d))
            return coeff(x, 0.0, z3, act) - coeff(x, 0.0, z3, z4)

        return jax.vmap(lambda x: jax.vmap(lambda d: one(x, d))(deltas))(alphas)

    aero = SweepAero(
        S=a.S, b=a.b, c=a.c, ref=f([shift, 0, 0]), alpha_grid=alphas, beta_grid=betas,
        static=static, rates=rates, delta_grid=deltas,
        surfaces=jnp.stack([surface(0), surface(1)]), wash=jnp.zeros((2, 1)),
        plates=PlateBody(f([0.05, 0.1, 1.0]), f([[0, 0, 0], [-0.1, 0, 0], [-0.02, 0, 0]]), f(6.0)),
        e=a.e, k_ge=a.k_ge, z_wing=a.z_wing, sweep_c2=a.sweep_c2,
    )  # fmt: skip
    drive = ElectricDrive(
        pos=w.prop_axis_offset[None], axis=f([[1.0, 0, 0]]), spin=w.prop_spin[None], D=p.D[None],
        CT=p.CT[None], CQ=p.CQ[None], K=p.KV[None], R=p.R[None], i0=p.i0[None],
        I_max=f([200.0]), J_rotor=p.J_rotor[None], I_aux=f(0.0), V_const=p.V_max, battery=battery,
    )  # fmt: skip
    return w, AssembledAircraft(
        mass=w.mass, inertia=w.inertia, aero=aero, prop=drive, act_tau=w.act_tau,
        act_rate=w.act_rate, act_min=w.act_min, act_max=w.act_max, contacts=w.contacts,
        gains=w.gains, prop_axis_offset=f([0, 0, 0]), prop_spin=f(1.0), name="twin",
        surface_mix=w.surface_mix,
    )  # fmt: skip


@pytest.fixture(scope="module")
def pair():
    return twin()


@pytest.mark.parametrize("shift", [0.0, 0.12])
def test_same_aircraft_as_tables(shift):
    """The flying wing written as tables trims and flies like the original, wherever the point
    is that the tables are about: so the CG can move without new aerodynamics."""
    w, v = twin(shift=shift)
    a, b = trim_fixed_wing(w, 14.0, 60.0), trim_fixed_wing(v, 14.0, 60.0)
    # Without a rudder neither can trim out the propeller torque completely.
    assert float(b.residual_norm) == pytest.approx(float(a.residual_norm), rel=0.05)
    assert float(b.alpha - a.alpha) / DEG == pytest.approx(0.0, abs=0.05)
    np.testing.assert_allclose(b.act_cmd, a.act_cmd, atol=2e-3)
    cmd = eqx.tree_at(lambda c: c.sticks, a.command(w), f([0.15, 0.1, 0.0, float(a.act_cmd[4])]))
    fly = lambda veh, s: substeps(
        veh, Environment.make(), s, cmd, jax.random.PRNGKey(0), 1 / 240, 240
    )
    s1, o1 = fly(w, a.state)
    s2, o2 = fly(v, b.state)
    np.testing.assert_allclose(o2["euler"], o1["euler"], atol=0.02)
    np.testing.assert_allclose(s2.rb.pos, s1.rb.pos, atol=0.15)


def test_any_attitude_and_standstill(pair):
    """Finite and bounded in every flow direction, and a dropped aircraft weathervanes."""
    _, v = pair
    env = Environment.make()

    def load(vel, omega):
        rb = RigidBodyState(f([0, 0, -100.0]), vel, f([1.0, 0, 0, 0]), omega)
        ad = air_data(rb, env, jnp.zeros(3))
        out = v.aero.forces_moments(
            ad, omega, jnp.zeros(2), ad.height_agl, thrust=jnp.zeros(1), prop_area=f([0.02])
        )
        return jnp.concatenate([out[0], out[1]])

    d = np.random.default_rng(1).normal(size=(300, 3))
    d = f(15.0 * d / np.linalg.norm(d, axis=1, keepdims=True))
    y = np.asarray(jax.vmap(lambda u: load(u, f([0.5, 0.5, 0.5])))(d))
    q_s = 0.5 * 1.2 * 15**2 * 0.257
    assert np.all(np.isfinite(y)) and np.abs(y[:, :3]).max() < 3 * q_s
    assert np.all(np.sum(y[:, :3] * np.asarray(d), 1) < 0.3 * q_s * 15)  # no energy from nowhere
    g = jax.jacfwd(load, (0, 1))(jnp.zeros(3), jnp.zeros(3))
    assert all(np.all(np.isfinite(x)) for x in g)


def test_battery_changes_the_state_only_when_present(pair):
    _, plain = pair
    assert plain.n_ext == 1
    batt = Battery.make(cells=3, capacity=1.3, R=0.03)
    _, v = twin(batt)
    assert v.n_ext == 2
    tr = trim_fixed_wing(v, 14.0, 60.0)
    assert float(tr.state.ext[1]) == 1.0
    s, out = substeps(
        v, Environment.make(), tr.state, tr.command(v), jax.random.PRNGKey(0), 1 / 240, 480
    )
    assert 0.99 < float(s.ext[1]) < 1.0
    np.testing.assert_allclose(out["battery"][0], s.ext[1], atol=1e-4)
    assert float(out["airspeed"]) == pytest.approx(14.0, abs=0.3)


def test_slipstream_gives_control_at_standstill(pair):
    _, v = pair
    v = eqx.tree_at(lambda a: a.aero.wash, v, jnp.full((2, 1), 0.5))
    rb = RigidBodyState.make(pos=(0.0, 0.0, -50.0))
    pitch = {}
    for name, wash in (("jet", 0.5), ("none", 0.0)):
        veh = eqx.tree_at(lambda a: a.aero.wash, v, jnp.full((2, 1), wash))
        s = veh.make_state(rb, act=jnp.array([-0.3, -0.3]), ext=jnp.array([1500.0]))
        cmd = Command.make(throttle=1.0)
        _, out = step(veh, Environment.make(), s, cmd, jax.random.PRNGKey(0), 1 / 240)
        pitch[name] = float(out["moment_b"][1])
    assert pitch["jet"] > pitch["none"] + 0.05  # trailing edges up: nose up


@pytest.mark.parametrize("battery", [None, Battery.make(cells=3, capacity=1.3, R=0.03)])
def test_gradients_through_a_flight(battery):
    _, v = twin(battery)
    tr = trim_fixed_wing(v, 14.0, 60.0)

    def loss(params, sticks):
        veh = eqx.combine(params, static)
        cmd = eqx.tree_at(lambda c: c.sticks, tr.command(v), sticks)
        s, _ = substeps(veh, Environment.make(), tr.state, cmd, jax.random.PRNGKey(0), 1 / 240, 60)
        return jnp.sum(s.rb.pos[2] ** 2) + jnp.sum(s.rb.omega**2)

    params, static = eqx.partition(v, eqx.is_inexact_array)
    sticks = f([0.1, 0.1, 0.0, 0.6])
    g, gs = jax.jit(jax.grad(loss, (0, 1)))(params, sticks)
    leaves = jax.tree.leaves(g)
    assert leaves and all(np.all(np.isfinite(x)) for x in leaves)
    assert abs(float(gs[1])) > 1e-3
    many = jax.vmap(lambda u: loss(params, sticks.at[1].set(u)))(jnp.linspace(-0.2, 0.2, 4))
    assert np.all(np.isfinite(many))
