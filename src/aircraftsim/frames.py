"""Frame conversions for the viewer (NumPy side; mirrored in viz/static/js/frames.js).

The simulator uses NED (north, east, down) and FRD body axes with quaternions
q = [w, x, y, z] rotating body -> NED. three.js uses a right-handed Y-up frame;
we map

    three = C @ ned,  C = [[0, 1, 0], [0, 0, -1], [-1, 0, 0]]

i.e. three.x = East, three.y = Up, three.z = South. The same C maps FRD body
coordinates into the model frame of the aircraft mesh, so the rotation in
three.js is C R C^T, whose quaternion is (w, C @ [x, y, z]).
This is the *only* place the convention is defined.
"""

from __future__ import annotations

import numpy as np

C_NED_TO_THREE = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, -1.0], [-1.0, 0.0, 0.0]])


def ned_to_three(p) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    return p @ C_NED_TO_THREE.T


def three_to_ned(p) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    return p @ C_NED_TO_THREE


def quat_ned_to_three(q) -> np.ndarray:
    """[w, x, y, z] (body->NED) -> three.js order [x, y, z, w]."""
    q = np.asarray(q, dtype=float)
    w, v = q[..., :1], q[..., 1:]
    v3 = v @ C_NED_TO_THREE.T
    return np.concatenate([v3, w], axis=-1)


def quat_to_dcm_np(q) -> np.ndarray:
    w, x, y, z = np.asarray(q, dtype=float)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def quat_xyzw_to_dcm(q3) -> np.ndarray:
    x, y, z, w = np.asarray(q3, dtype=float)
    return quat_to_dcm_np([w, x, y, z])
