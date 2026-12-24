"""ISA atmosphere, steady wind and a keyed turbulence model.

ISA (troposphere + lower stratosphere) per the US Standard Atmosphere 1976.
Altitude is clamped to [-1 km, 20 km] (documented hard clamp).

Turbulence: a first-order Gauss-Markov approximation of the Dryden spectrum
(MIL-F-8785C), one filter per NED axis, driven by explicit PRNG keys
(design rule 8). Intensity 0 disables it.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp

Array = jax.Array

T0 = 288.15
P0 = 101325.0
RHO0 = 1.225
LAPSE = 0.0065
R_AIR = 287.05287
G0 = 9.80665
GAMMA = 1.4
H_TROPO = 11000.0


class Atmosphere(eqx.Module):
    rho: Array
    temperature: Array
    pressure: Array
    speed_of_sound: Array


def isa(h: Array, delta_temperature: Array | float = 0.0) -> Atmosphere:
    """ISA at geometric altitude h [m] (MSL), optional temperature offset [K]."""
    h = jnp.clip(h, -1000.0, 20000.0)
    t_tropo = T0 - LAPSE * jnp.minimum(h, H_TROPO)
    p_tropo = P0 * (t_tropo / T0) ** (G0 / (LAPSE * R_AIR))
    t11 = T0 - LAPSE * H_TROPO
    p_strat = p_tropo * jnp.exp(-G0 * jnp.maximum(h - H_TROPO, 0.0) / (R_AIR * t11))
    temperature = t_tropo + delta_temperature
    rho = p_strat / (R_AIR * temperature)
    a = jnp.sqrt(GAMMA * R_AIR * temperature)
    return Atmosphere(rho, temperature, p_strat, a)


def turbulence_step(
    gust: Array, airspeed: Array, sigma: Array, length: Array, key: Array, dt: float
) -> Array:
    """Advance the NED gust velocity (3,) by one step of a Dryden-like Gauss-Markov process.

    Correlation time is L / V (frozen-turbulence hypothesis); a floor on V keeps it
    finite when hovering.
    """
    v = jnp.sqrt(airspeed * airspeed + 25.0)  # floor ~5 m/s
    a = jnp.exp(-v * dt / length)
    n = jax.random.normal(key, (3,), dtype=gust.dtype)
    return a * gust + sigma * jnp.sqrt(1.0 - a * a) * n
