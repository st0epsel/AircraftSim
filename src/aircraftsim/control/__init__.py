"""Flight code: controllers written by the user, in Python, JAX or C++.

Scripts need ``node``, ``Sub``, ``Pub`` and ``param`` (light: no JAX is imported). JAX controllers
import ``JaxController`` from ``aircraftsim.control.loop``.
Concept: docs/concepts/signal-channels.md. Guide: docs/writing-controllers.md."""

from .node import Pub, Sub, node, param

__all__ = ["Pub", "Sub", "node", "param"]
