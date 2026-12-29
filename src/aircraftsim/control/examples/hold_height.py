"""Any quad: the built-in controller flies, this script works the throttle to hold the height.

The throttle stick commands climb: in the middle the quad stays at its height. Fly it in Angle
mode."""

from aircraftsim.control import Pub, Sub, node, param

climb = param("climb", 3.0, 0.5, 10)  # [m/s] at full stick
k_height = param("k_height", 1.5, 0, 5)  # [1/s] height error to climb rate
kp = param("kp", 0.06, 0, 0.5)  # throttle per m/s
ki = param("ki", 0.05, 0, 0.5)

target = None  # [m]
hover = 0.25  # throttle that carries the weight, learnt in flight


@node(rate=60)
def hold(
    time=Sub("/time"),
    rc=Sub("/rc"),
    position=Sub("/position"),
    velocity=Sub("/velocity"),
    sticks=Pub("/cmd/sticks"),
    show=Pub("/debug/height_error"),
):
    global target, hover
    if target is None:
        target = position.height
    if rc.throttle < 0.03 and position.height < 0.3:  # still on the ground
        target = position.height
        sticks.send(rc.roll, rc.pitch, rc.yaw, 0.0, rc.mode)
        return
    wish = climb.value * 2 * (rc.throttle - 0.5)
    wish = 0.0 if abs(wish) < 0.1 * climb.value else wish
    target += wish * time.dt
    error = target - position.height
    rate_error = wish + k_height.value * error - (-velocity.ned[2])
    hover = min(max(hover + ki.value * rate_error * time.dt, 0.0), 0.8)
    throttle = min(max(hover + kp.value * rate_error, 0.0), 1.0)
    show.send(error)
    sticks.send(rc.roll, rc.pitch, rc.yaw, throttle, rc.mode)
