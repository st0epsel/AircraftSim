"""6-DOF rigid-body equations of motion (Newton-Euler in the body frame).

State: position in NED, velocity in body axes (u, v, w), attitude quaternion
(body -> NED) and body angular rate (p, q, r). Forces and moments are given in
body axes about the centre of gravity; gravity is added here.

    p_dot     = R(q) v
    v_dot     = F/m + R(q)^T g_ned - omega x v
    q_dot     = 0.5 q ⊗ [0, omega]
    omega_dot = J^{-1} (M - omega x J omega)
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp

from .rotations import quat_derivative, quat_normalize, quat_to_dcm

Array = jax.Array


class RigidBodyState(eqx.Module):
    pos: Array  # (3,) NED position [m]
    vel: Array  # (3,) body-axis velocity w.r.t. the inertial frame [m/s]
    quat: Array  # (4,) body -> NED, scalar first
    omega: Array  # (3,) body angular rate [rad/s]

    @staticmethod
    def make(
        pos=(0.0, 0.0, 0.0), vel=(0.0, 0.0, 0.0), quat=(1.0, 0.0, 0.0, 0.0), omega=(0.0, 0.0, 0.0)
    ):
        f = lambda a: jnp.asarray(a, dtype=jnp.result_type(float))
        return RigidBodyState(f(pos), f(vel), f(quat), f(omega))

    def normalized(self) -> RigidBodyState:
        return eqx.tree_at(lambda s: s.quat, self, quat_normalize(self.quat))

    def vel_ned(self) -> Array:
        return quat_to_dcm(self.quat) @ self.vel


def rigid_body_derivative(
    s: RigidBodyState, mass: Array, inertia: Array, force_b: Array, moment_b: Array, g: Array
) -> RigidBodyState:
    r = quat_to_dcm(s.quat)
    g_b = r.T @ jnp.array([0.0, 0.0, 1.0], dtype=s.vel.dtype) * g
    pos_dot = r @ s.vel
    vel_dot = force_b / mass + g_b - jnp.cross(s.omega, s.vel)
    quat_dot = quat_derivative(s.quat, s.omega)
    h = inertia @ s.omega
    omega_dot = jnp.linalg.solve(inertia, moment_b - jnp.cross(s.omega, h))
    return RigidBodyState(pos_dot, vel_dot, quat_dot, omega_dot)


def inertia_matrix(
    jx: float, jy: float, jz: float, jxz: float = 0.0, jxy: float = 0.0, jyz: float = 0.0
) -> Array:
    """Body inertia tensor (products of inertia with the aerospace sign convention)."""
    return jnp.array(
        [[jx, -jxy, -jxz], [-jxy, jy, -jyz], [-jxz, -jyz, jz]], dtype=jnp.result_type(float)
    )
