"""The channels between the simulation and flight code, and their layout as one flat vector of
``float32``. The C++ structs in ``cpp/flight_code.h`` have the same layout (tested).
Concept: docs/concepts/signal-channels.md. No JAX here: scripts import this."""

from __future__ import annotations

from collections import namedtuple

#: channel: {field: number of values}
FIELDS = {
    "time": {"t": 1, "dt": 1},
    "rc": {
        **{k: 1 for k in ("roll", "pitch", "yaw", "throttle", "mode", "arm", "flaps", "brake")},
        "transition": 1,
        "aux": 6,
    },
    "imu": {"gyro": 3, "accel": 3},
    "attitude": {"quat": 4, "euler": 3},
    "position": {"ned": 3, "height": 1},
    "velocity": {"ned": 3},
    "airspeed": {"speed": 1},
    "magnetometer": {"field": 3},
    "gps": {"ned": 3, "velocity": 3, "fresh": 1},
    "battery": {"charge": 1, "voltage": 1, "current": 1},
    "course": {"active": 1, "gate": 3, "heading": 1, "point": 3, "direction": 3},
    "obstacles": {"active": 1, "distance": 1, "direction": 3},
}
#: What the game layer adds once per frame, at the end of the vector.
FRAME = ("course", "obstacles")
#: command level: names of its values. ``actuators`` depends on the aircraft.
LEVELS = {
    "sticks": ("roll", "pitch", "yaw", "throttle", "mode"),
    "torque": ("roll", "pitch", "yaw", "throttle"),
    "actuators": (),
}
N_OUT = 16  # values of a command, unused ones are 0
N_DEBUG = 16

TYPES = {name: namedtuple(name.capitalize(), fields) for name, fields in FIELDS.items()}
Inputs = namedtuple("Inputs", FIELDS)

SLICES: dict[str, dict[str, slice]] = {}
_k = 0
for _name, _fields in FIELDS.items():
    SLICES[_name] = {}
    for _field, _n in _fields.items():
        SLICES[_name][_field] = slice(_k, _k + _n)
        _k += _n
N_IN = _k
N_FRAME = sum(sum(FIELDS[c].values()) for c in FRAME)


#: The Earth's field, north, east, down [uT]: central Europe.
EARTH_FIELD = (21.4, 1.2, 43.0)


def channel(name: str, vector):
    """One channel out of the vector: a named tuple of numbers and small arrays."""
    get = lambda f, s: vector[s.start] if FIELDS[name][f] == 1 else vector[s]
    return TYPES[name](*(get(f, s) for f, s in SLICES[name].items()))


def unpack(vector) -> Inputs:
    """All channels of a vector (NumPy or JAX), e.g. ``unpack(v).imu.gyro``."""
    return Inputs(*(channel(name, vector) for name in FIELDS))
