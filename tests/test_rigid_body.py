import jax
import jax.numpy as jnp
import numpy as np

from aircraftsim.fdm.integrators import rk4
from aircraftsim.fdm.rigid_body import RigidBodyState, inertia_matrix, rigid_body_derivative


def _roll(s, m, j, f, mo, g, dt, n):
    def body(s, _):
        s2, _ = rk4(lambda x: (rigid_body_derivative(x, m, j, f, mo, g), None), s, dt)
        return s2.normalized(), None

    return jax.lax.scan(body, s, None, length=n)[0]


def test_free_fall(x64):
    s = RigidBodyState.make(vel=(10.0, 0.0, 0.0))
    s2 = _roll(s, 2.0, inertia_matrix(1, 1, 1), jnp.zeros(3), jnp.zeros(3), 9.81, 0.01, 100)
    np.testing.assert_allclose(s2.pos, [10.0, 0.0, 0.5 * 9.81], atol=1e-9)


def test_torque_free_rotation_conserves_energy_and_momentum(x64):
    j = inertia_matrix(0.8, 1.1, 1.7, jxz=0.12)
    s = RigidBodyState.make(omega=(1.0, 0.3, -2.0))
    s2 = _roll(s, 1.0, j, jnp.zeros(3), jnp.zeros(3), 0.0, 1e-3, 5000)
    e = lambda st: 0.5 * st.omega @ j @ st.omega
    from aircraftsim.fdm.rotations import quat_to_dcm

    h = lambda st: quat_to_dcm(st.quat) @ (j @ st.omega)
    np.testing.assert_allclose(e(s2), e(s), rtol=1e-8)
    np.testing.assert_allclose(h(s2), h(s), atol=1e-8)
