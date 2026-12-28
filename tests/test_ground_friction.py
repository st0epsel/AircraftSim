"""Rolling friction: aircraft come to rest without a brake and can still take off
(docs/concepts/ground-contact-and-crashes.md, section 1)."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aircraftsim.aircraft import REGISTRY
from aircraftsim.fdm.ground import MU_ROLL_GRASS
from aircraftsim.fdm.types import Command
from aircraftsim.fdm.vehicle import substeps
from aircraftsim.sources.fdm_source import FDMSource

KEY = jax.random.PRNGKey(0)
CHUNK = 0.5  # s of simulated time per call


def _roll(src, throttle):
    """Compiled roll-out of ``CHUNK`` seconds on the ground: stabilized, no brake."""
    dt = 1.0 / src.entry.physics_hz
    cmd = Command.make(throttle=throttle, mode=1.0, brake=0.0)
    run = eqx.filter_jit(
        lambda s: substeps(src.vehicle, src.env, s, cmd, KEY, dt, round(CHUNK / dt))
    )

    def until(s, stop, t_max):
        t = 0.0
        while t < t_max:
            s, out = run(s)
            t += CHUNK
            speed = float(jnp.hypot(out["vel_ned"][0], out["vel_ned"][1]))
            assert np.isfinite(speed)
            if stop(speed):
                return t, s
        pytest.fail(f"{src.entry.name}: still at {speed:.2f} m/s after {t:.0f} s")

    return until


@pytest.mark.parametrize(
    "name, speed, t_takeoff, t_stop", [("aerosonde", 17.0, 5.0, 18.0), ("c172p", 28.0, 32.0, 40.0)]
)
def test_takes_off_and_stops_without_brake(name, speed, t_takeoff, t_stop):
    src = FDMSource(REGISTRY[name], frame_hz=60.0)
    _, s = _roll(src, 1.0)(src._ground_state(), lambda v: v >= speed, t_takeoff)
    _roll(src, 0.0)(s, lambda v: v < 0.02, t_stop)


def test_wheels_use_the_grass_coefficient():
    for name in ("aerosonde", "c172p"):
        entry = REGISTRY[name]
        mu = np.asarray(entry.build().contacts.mu_roll)
        gear = np.asarray(entry.crash.gear)
        np.testing.assert_allclose(mu[gear], MU_ROLL_GRASS, rtol=1e-6)
        assert np.all(mu[~gear] >= 0.15)
