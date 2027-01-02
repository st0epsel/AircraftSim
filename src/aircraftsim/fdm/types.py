"""Core pytrees shared by all vehicles: simulation state, pilot/policy command, environment."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp

from .rigid_body import RigidBodyState
from .terrain import Terrain

Array = jax.Array


def _f(x):
    return jnp.asarray(x, dtype=jnp.result_type(float))


class SimState(eqx.Module):
    """Complete simulation state of one vehicle.

    ``rb``, ``act`` and ``ext`` are continuous states integrated by RK4;
    ``ctrl`` holds discrete onboard-controller states (integrators); ``gust``
    the turbulence velocity (NED); ``t`` the simulation time.
    """

    rb: RigidBodyState
    act: Array  # actuator states (surface deflections [rad] or motor speeds [rad/s])
    ext: Array  # other continuous states (e.g. propeller speed)
    ctrl: Array  # onboard controller states
    gust: Array  # (3,) NED turbulence velocity [m/s]
    t: Array  # () [s]


class Command(eqx.Module):
    """Pilot (or policy) command, normalised like an RC transmitter.

    sticks = [roll, pitch, yaw, throttle]; roll/pitch/yaw in [-1, 1]
    (right, pull-back / nose-up, nose-right positive), throttle in [0, 1].
    mode: 0 = manual (fixed-wing) / acro (multirotor),
          1 = stabilised (fixed-wing) / angle (multirotor).
    trim = [aileron, elevator, rudder] offsets in normalised stick units.
    aux  = [brake, flaps, arm, spare] in [0, 1].
    """

    sticks: Array
    mode: Array
    trim: Array
    aux: Array

    @staticmethod
    def make(
        roll=0.0,
        pitch=0.0,
        yaw=0.0,
        throttle=0.0,
        mode=0.0,
        trim=(0.0, 0.0, 0.0),
        brake=0.0,
        flaps=0.0,
        arm=1.0,
    ):
        return Command(
            _f([roll, pitch, yaw, throttle]), _f(mode), _f(trim), _f([brake, flaps, arm, 0.0])
        )


class Environment(eqx.Module):
    """World parameters (all differentiable). Perturbation hooks default to zero."""

    g: Array
    wind_ned: Array  # (3,) steady wind [m/s] (direction the air moves *to*)
    turb_sigma: Array  # (3,) turbulence intensity [m/s]; 0 disables
    turb_length: Array  # (3,) turbulence length scale [m]
    terrain: Terrain  # height of the ground around the aircraft (flat at NED z = 0)
    origin_alt: Array  # () MSL altitude of the NED origin [m]
    delta_temperature: Array  # () ISA temperature offset [K]
    ext_force_b: Array  # (3,) external force perturbation, body axes [N]
    ext_moment_b: Array  # (3,) external moment perturbation, body axes [N m]

    @staticmethod
    def make(
        wind_ned=(0.0, 0.0, 0.0),
        turb_sigma=(0.0, 0.0, 0.0),
        turb_length=(200.0, 200.0, 50.0),
        origin_alt=0.0,
        g=9.80665,
    ):
        return Environment(
            g=_f(g),
            wind_ned=_f(wind_ned),
            turb_sigma=_f(turb_sigma),
            turb_length=_f(turb_length),
            terrain=Terrain.flat(),
            origin_alt=_f(origin_alt),
            delta_temperature=_f(0.0),
            ext_force_b=_f([0.0, 0.0, 0.0]),
            ext_moment_b=_f([0.0, 0.0, 0.0]),
        )
