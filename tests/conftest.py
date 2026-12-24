import os

# Tests run CPU-only by default (works on every machine); override with JAX_PLATFORMS=cuda.
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax  # noqa: E402
import pytest  # noqa: E402


@pytest.fixture
def x64():
    """Run a test in float64 (validation / finite-difference gradient checks)."""
    with jax.enable_x64(True):
        yield
