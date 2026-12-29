import jax
import jax.numpy as jnp
import numpy as np
from jax.test_util import check_grads

from aircraftsim.fdm import interp, smooth
from aircraftsim.fdm.rotations import (
    euler_from_quat,
    quat_conj,
    quat_from_euler,
    quat_mul,
    quat_to_dcm,
    quat_to_rotvec,
)


def test_safe_functions_have_finite_gradients_at_zero():
    z = jnp.zeros(3)
    for fn in (lambda x: smooth.safe_norm(x), lambda x: jnp.sum(smooth.safe_normalize(x))):
        g = jax.grad(fn)(z)
        assert jnp.all(jnp.isfinite(g))
    g = jax.grad(lambda x: smooth.safe_atan2(x[0], x[1]))(jnp.zeros(2))
    assert jnp.all(jnp.isfinite(g))
    for fn in (smooth.smooth_abs, smooth.smooth_sign, smooth.safe_sqrt):
        assert jnp.isfinite(jax.grad(fn)(0.0))


def test_soft_clip_is_identity_inside_and_flat_outside():
    x = jnp.linspace(-2, 2, 101)
    y = smooth.soft_clip(x, -1.0, 1.0, 200.0)
    inside = jnp.abs(x) < 0.9
    assert jnp.max(jnp.abs(y[inside] - x[inside])) < 1e-2
    assert jnp.all(y <= 1.0 + 1e-2) and jnp.all(y >= -1.0 - 1e-2)


def test_interp1d_linear_and_cubic_reproduce_knots_and_clamp(x64):
    xp = jnp.array([-1.0, 0.0, 0.5, 2.0])
    fp = jnp.array([1.0, 0.0, 0.25, 4.0])
    for f in (interp.interp1d, interp.interp1d_cubic):
        for xi, yi in zip(xp, fp, strict=True):
            np.testing.assert_allclose(f(xi, xp, fp), yi, atol=1e-12)
        np.testing.assert_allclose(f(-5.0, xp, fp), 1.0)
        np.testing.assert_allclose(f(5.0, xp, fp), 4.0)
    # Cubic is C1: derivative continuous at an interior knot.
    d = jax.grad(lambda x: interp.interp1d_cubic(x, xp, fp))
    np.testing.assert_allclose(d(0.5 - 1e-7), d(0.5 + 1e-7), rtol=1e-4)


def test_interpnd_matches_bilinear_function(x64):
    gx = jnp.linspace(0, 1, 5)
    gy = jnp.linspace(-1, 1, 7)
    vals = 2 * gx[:, None] + 3 * gy[None, :] + 1
    np.testing.assert_allclose(
        interp.interpnd((0.33, 0.21), (gx, gy), vals), 2 * 0.33 + 3 * 0.21 + 1, atol=1e-12
    )
    check_grads(lambda v: interp.interpnd((0.33, 0.21), (gx, gy), v), (vals,), order=1)


def test_quaternion_euler_roundtrip_and_dcm(x64):
    e = jnp.array([0.3, -0.4, 2.0])
    q = quat_from_euler(*e)
    np.testing.assert_allclose(euler_from_quat(q), e, atol=1e-12)
    r = quat_to_dcm(q)
    np.testing.assert_allclose(r @ r.T, jnp.eye(3), atol=1e-12)
    # Nose-up pitch: body x points up (negative NED z).
    rp = quat_to_dcm(quat_from_euler(0.0, 0.5, 0.0))
    assert rp[2, 0] < 0
    # rotvec of q ⊗ conj(q) is zero; of a known rotation is the axis-angle.
    np.testing.assert_allclose(quat_to_rotvec(quat_mul(q, quat_conj(q))), 0.0, atol=1e-9)
    np.testing.assert_allclose(
        quat_to_rotvec(quat_from_euler(0.2, 0.0, 0.0)), [0.2, 0, 0], atol=1e-12
    )


def test_gradient_exactly_on_a_breakpoint(x64):
    """A surface at 0 degrees is always on one. The slope there is that of its surroundings."""
    xp = jnp.array([-2.0, -0.5, 0.0, 1.0, 3.0])
    fp = jnp.array([1.0, 0.2, 0.0, 0.7, -1.0])
    two = lambda x: interp.interp2d_cubic(x, x, xp, xp, fp[:, None] + fp[None, :])
    for f in (lambda x: interp.interp1d_cubic(x, xp, fp), two):
        for x in xp[1:-1]:
            near = (f(x + 1e-6) - f(x - 1e-6)) / 2e-6
            np.testing.assert_allclose(jax.grad(f)(x), near, atol=1e-5)
    line = lambda x: interp.interp1d(x, xp, 2.0 * xp)
    np.testing.assert_allclose(jax.vmap(jax.grad(line))(xp[1:-1]), 2.0, atol=1e-12)
    np.testing.assert_allclose(jax.vmap(jax.grad(line))(jnp.array([-3.0, 4.0])), 0.0)
    ends = jax.vmap(jax.grad(line))(jnp.array([-2.0, 3.0]))
    np.testing.assert_allclose(ends, 1.0)  # held beyond the table: the mean of both sides
