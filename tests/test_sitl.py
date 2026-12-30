"""The bridge to ArduPilot's firmware, against a simulated one. See docs/writing-controllers.md."""

import json
import socket
import struct
import threading

import numpy as np
import pytest

from aircraftsim.aircraft import lookup
from aircraftsim.app.sitl import Bridge, SitlSession, motor_order
from aircraftsim.viz.protocol import ControlFrame

RATE = 800


def packet(count, pwm, magic=18458, channels=16):
    pwm = list(pwm) + [0] * (channels - len(pwm))
    return struct.pack(f"<HHI{channels}H", magic, RATE, count, *pwm)


def session(name, tmp_path, **kw):
    s = SitlSession(name, world="flat", log_dir=tmp_path, record=False, **kw)
    s.select(name)
    return s


@pytest.fixture(scope="module")
def quad(tmp_path_factory):
    s = session("quad_x250", tmp_path_factory.mktemp("logs"))
    yield s
    s.close()


def talk(bridge, n, pwm, start=0):
    out = None
    for i in range(n):
        reply = bridge.answer(packet(start + i, pwm))
        assert reply[:1] == reply[-1:] == b"\n" and b" " not in reply
        out = json.loads(reply)
    return out


def test_motor_numbers():
    v = lookup("quad_x250").build()
    assert motor_order(v) == ([1, 4, 2, 3], 1)  # ours: front right, rear right, rear left, ...
    import dataclasses

    turning = lambda s: dataclasses.replace(v, prop=dataclasses.replace(v.prop, spin=s))
    r = turning(-v.prop.spin)
    assert motor_order(r) == ([2, 1, 3, 4], 18)
    with pytest.raises(ValueError):
        motor_order(turning(abs(v.prop.spin)))


def test_quad_stands_climbs_and_turns(quad):
    b = Bridge(quad)
    rest = talk(b, 100, [1000] * 4)
    assert rest["timestamp"] == pytest.approx(100 / RATE)
    assert np.allclose(rest["imu"]["accel_body"], [0, 0, -9.81], atol=0.3)
    assert abs(rest["position"][2]) < 0.05 and rest["quaternion"][0] == pytest.approx(1, abs=1e-3)
    up = talk(b, 400, [1650] * 4, start=100)
    assert up["velocity"][2] < -0.5 and abs(up["quaternion"][1]) < 0.01
    # Motors 1 (front right) and 4 (rear right) slower: it rolls to the right.
    roll = talk(b, 40, [1600, 1650, 1650, 1600], start=500)
    assert roll["imu"]["gyro"][0] > 0.3 and abs(roll["imu"]["gyro"][1]) < 0.1
    # The frame for the viewer shows the same place.
    frame = quad.tick()[-1]
    assert frame["pos"] == pytest.approx(roll["position"], abs=1e-3) and frame["code"] is None
    # Restarted: back on the ground, and the clock begins again.
    again = talk(b, 1, [1000] * 4)
    assert abs(again["position"][2]) < 0.05 and again["timestamp"] == pytest.approx(1 / RATE)


def test_lost_repeated_and_foreign_packets(quad):
    b = Bridge(quad)
    first = b.answer(packet(0, [1500] * 4))
    assert b.answer(packet(0, [1900] * 4)) == first  # asked again: not simulated twice
    assert json.loads(b.answer(packet(3, [1500] * 4)))["timestamp"] == pytest.approx(2 / RATE)
    assert b.answer(b"hello") is None and b.answer(b"") is None
    assert b.answer(packet(4, [1500] * 4, magic=1)) is None
    assert b.answer(packet(4, [1500] * 4)[:-2]) is None
    assert b.answer(packet(4, [1500] * 4, magic=29569, channels=32)) is not None


def test_the_radio_goes_through(quad):
    now = [100.0]
    quad._clock = lambda: now[0]
    b = Bridge(quad)
    assert "rc" not in talk(b, 1, [1000] * 4)  # nobody there: ArduPilot's own radio counts
    quad.handle({"type": "controls", "sticks": [0.5, -1, 0, 0.25], "mode": 1, "code": False})
    rc = talk(b, 1, [1000] * 4, start=1)["rc"]
    assert [rc[f"rc_{i}"] for i in range(1, 9)] == [1750, 1000, 1250, 1500, 1900, 1000, 1000, 1900]
    now[0] += 1
    assert "rc" not in talk(b, 1, [1000] * 4, start=2)
    # Without a pilot nothing stands still, unlike when flying oneself.
    assert quad.effective_control() == quad.control and not quad.hold


def test_aeroplane_over_the_network(tmp_path):
    s = session("aerosonde", tmp_path)
    server = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    server.bind(("127.0.0.1", 0))
    client = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    client.settimeout(10)
    threading.Thread(target=Bridge(s).serve, args=(server,), daemon=True).start()
    try:
        s.reset("air")
        s.source.pilot = ControlFrame()
        client.sendto(packet(0, [1500, 1500, 1000, 1500]), server.getsockname())
        client.recv(4096)
        s.reset("air")
        for i in range(1, 160):  # ailerons to the right, stick back
            client.sendto(packet(i, [1600, 1650, 1500, 1500]), server.getsockname())
            got = json.loads(client.recv(4096))
        assert got["imu"]["gyro"][0] > 0.1 and got["imu"]["gyro"][1] > 0.02
        assert got["airspeed"] == pytest.approx(25, abs=2) and got["battery"]["voltage"] > 5
    finally:
        client.close()
        server.close()
        s.close()


@pytest.mark.parametrize("name", ["winged_quad", "tiltrotor"])
def test_aircraft_that_do_both_fly_as_quadplanes(name, tmp_path):
    """Surfaces and throttle on outputs 1 to 4, lifting motors from 5, tilt servos on 9 and 10."""
    s = session(name, tmp_path)
    over = lambda reply: np.hypot(*reply["velocity"][:2])
    try:
        told = dict(p.split() for p in s.source.parameters())
        assert told["Q_ENABLE"] == "1" and told["SERVO5_FUNCTION"] == "33"
        assert ("Q_TILT_MASK" in told) == (name == "tiltrotor")
        assert told["Q_FRAME_CLASS"] == {"winged_quad": "1", "tiltrotor": "7"}[name]
        b = Bridge(s)
        up = [1200, 1200] if name == "tiltrotor" else [0, 0]
        still = [1500, 1500, 1000, 1500]
        rest = talk(b, 60, [*still, *[1000] * 4, *up])
        assert 0.1 < -rest["position"][2] < 0.2  # its CG, standing on its feet
        rise = talk(b, 400, [*still, *[1650] * 4, *up], start=60)
        assert rise["velocity"][2] < -0.3 and over(rise) < 0.5
        if name == "tiltrotor":
            ahead = talk(b, 300, [*still, *[1650] * 4, 1700, 1700], start=460)
            assert over(ahead) > over(rise) + 0.5  # tilted forward it pulls
        else:
            ahead = talk(b, 300, [1500, 1500, 1900, 1500, *[1650] * 4, 0, 0], start=460)
            assert over(ahead) > over(rise) + 0.5  # the pusher pushes
    finally:
        s.close()
