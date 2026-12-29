"""Quad, Acro in Python: the sticks command body rates, a PID per axis holds them."""

import math

from aircraftsim.control import Pub, Sub, node, param

max_rate = param("max_rate", 400, 50, 1000)  # [deg/s] at full stick
kp = param("kp", 0.10, 0, 1)
ki = param("ki", 0.15, 0, 2)
kd = param("kd", 0.0010, 0, 0.02)
kp_yaw = param("kp_yaw", 0.6, 0, 3)
D_CUTOFF = 60.0  # [Hz] of the low-pass on the measured rate for D

integral = [0.0, 0.0, 0.0]
slow = [0.0, 0.0, 0.0]  # low-passed rates


def limit(x, low, high):
    return min(max(x, low), high)


@node(rate=480)
def rate_loop(
    time=Sub("/time"),
    rc=Sub("/rc"),
    imu=Sub("/imu"),
    cmd=Pub("/cmd/torque"),
    roll_error=Pub("/debug/roll_error"),
):
    sticks = (rc.roll, rc.pitch, rc.yaw)
    out = []
    a = 1 - math.exp(-2 * math.pi * D_CUTOFF * time.dt)
    for i in range(3):
        error = sticks[i] * math.radians(max_rate.value) - imu.gyro[i]
        if rc.throttle < 0.03:  # on the ground nothing may add up
            integral[i] = 0.0
        else:
            integral[i] = limit(integral[i] + error * time.dt, -0.5, 0.5)
        before = slow[i]
        slow[i] += a * (imu.gyro[i] - slow[i])
        rate_dot = (slow[i] - before) / time.dt
        p, d = (kp_yaw.value, 0.0) if i == 2 else (kp.value, kd.value)
        out.append(limit(p * error + ki.value * integral[i] - d * rate_dot, -1, 1))
        if i == 0:
            roll_error.send(error)
    cmd.send(*out, rc.throttle)
