"""A place for a filter of your own, in Python with NumPy. Every function in this file is a block
of the canvas. Whatever JAX can't follow runs in a process of its own: fine for flying, but
without gradients."""

import numpy as np


def my_filter(position: 3, fresh, dt, trust: (0, 1) = 1.0, memory=np.zeros(3)):  # noqa: B008
    """Passes on the last measurement. Replace it with your filter."""
    # position, fresh: inputs of the block (3 values; 1 when there is a new measurement)
    # dt:              time since the last update [s]
    # trust:           a constant with its limits, changed on the canvas or in flight
    # memory:          what this function returned as memory the last time, first np.zeros(3)
    estimate = memory
    if fresh > 0.5:
        estimate = memory + trust * (position - memory)
    return {"position": estimate}, estimate
