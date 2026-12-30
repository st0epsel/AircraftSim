"""A place for a filter of your own, in JAX. It runs inside the simulation step, so a diagram with
it can be trained with gradients. Every function in this file is a block of the canvas."""

import jax.numpy as jnp


def my_filter(position: 3, fresh, dt, trust: (0, 1) = 1.0, memory=jnp.zeros(3)):  # noqa: B008
    """Passes on the last measurement. Replace it with your filter."""
    # position, fresh: inputs of the block (3 values; 1 when there is a new measurement)
    # dt:              time since the last update [s]
    # trust:           a constant with its limits, changed on the canvas or in flight
    # memory:          what this function returned as memory the last time, first jnp.zeros(3).
    #                  It can also be a dict, e.g. {"x": jnp.zeros(6), "P": jnp.eye(6)}.
    # No if on a signal: use jnp.where.
    estimate = memory + jnp.where(fresh > 0.5, trust, 0.0) * (position - memory)
    return {"position": estimate}, estimate
