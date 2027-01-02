"""ArduPilot's real firmware flies a simulated aircraft: ``aircraftsim sitl``.

ArduPilot runs as a program on the PC (SITL, "software in the loop") and asks a simulator for the
physics over UDP, one packet per step: servo and motor signals come in, sensor values go back. It
waits for every answer, so both run in step. Protocol: ArduPilot, libraries/SITL/examples/JSON.
How to use it: docs/writing-controllers.md."""

from __future__ import annotations

import json
import logging
import math
import socket
import struct
import threading
from functools import cached_property

import jax
import jax.numpy as jnp
import numpy as np

from ..aircraft import lookup
from ..control.channels import N_OUT
from ..control.loop import commanded_step
from ..fdm.models.airframe import Airframe
from ..fdm.rotations import quat_to_dcm
from ..fdm.types import Command
from ..fdm.vehicle import air_data
from ..sim.crash import contact_peaks
from ..sources.fdm_source import FDMSource
from ..viz.protocol import ControlFrame
from .live import FAILSAFE_TIMEOUT, LiveSession

log = logging.getLogger("aircraftsim.sitl")

MAGIC = {18458: 16, 29569: 32}  # first number of a packet: how many servo channels follow
# ArduPilot's frame types (libraries/AP_Motors/AP_MotorsMatrix.cpp): the motors 1, 2, ... as
# (direction from the nose [deg, right positive], turns left seen from above)
FRAMES = {
    4: {
        1: ((45, True), (-135, True), (-45, False), (135, False)),
        18: ((135, True), (45, False), (-135, False), (-45, True)),  # motors reversed
    },
    6: {1: ((90, False), (-90, True), (-30, False), (150, True), (30, True), (-150, False))},
}
# QuadPlane with three lifting motors (Q_FRAME_CLASS 7): two in front that may tilt, one behind
TRI = {1: 45, 2: -45, 4: 180}
RHO0 = 1.225  # kg/m^3, for the airspeed an airspeed sensor shows


def motor_order(vehicle) -> tuple[list[int], int]:
    """ArduPilot's motor number (1...) of each of our lifting rotors, and its FRAME_TYPE."""
    if isinstance(vehicle, Airframe):
        lifts = np.asarray(vehicle.lift) > 0
        at = vehicle.tilts.hover if vehicle.tilts is not None else None
        pos = np.asarray(vehicle.thrusters(at)[0])[lifts]
        spin = np.asarray(vehicle.prop.spin)[lifts]
    else:
        pos, spin = np.asarray(vehicle.rotor_pos), np.asarray(vehicle.rotor_spin)
    if len(pos) == 3:  # their directions don't matter: a servo makes the yaw
        turn = lambda p, a: abs((math.degrees(math.atan2(p[1], p[0])) - a + 180) % 360 - 180)
        out = [min(TRI, key=lambda n: turn(p, TRI[n])) for p in pos]
        if sorted(out) == sorted(TRI):
            return out, 0
    for kind, motors in FRAMES.get(len(pos), {}).items():
        out = []
        for (x, y, _), s in zip(pos, spin, strict=True):
            angle = math.degrees(math.atan2(y, x))
            turn = [abs((angle - a + 180) % 360 - 180) for a, _ in motors]
            number = int(np.argmin(turn))
            if (s > 0) == motors[number][1]:
                out.append(number + 1)
        if len(set(out)) == len(pos):
            return out, kind
    raise ValueError(
        "none of ArduPilot's X frames has the rotors and their directions like this aircraft: "
        "give the motor number of each rotor with --motors, for a frame of your own there"
    )


class SitlSource(FDMSource):
    """The same aircraft, but ArduPilot moves it: ``exchange`` advances the physics, and
    ``step``, called by the viewer's loop, only shows where it is."""

    def __init__(self, entry, frame_hz: float = 60.0, motors: list[int] | None = None):
        super().__init__(entry, frame_hz)
        self.guard = threading.RLock()
        self.pilot = ControlFrame()
        self._out = self._peaks = None
        self.quad = entry.hovers
        self.both = entry.hovers and entry.glides  # a QuadPlane
        self.frame_type = None
        if self.quad and motors is None:
            motors, self.frame_type = motor_order(self.vehicle)
        v = self.vehicle
        #: Places of the lifting motors among the actuators.
        self.lifting = list(range(v.n_act)) if self.quad else []
        if self.quad and isinstance(v, Airframe):
            first = v.n_surf + v.n_tilt
            self.lifting = [first + int(i) for i in np.flatnonzero(np.asarray(v.lift))]
        n = len(self.lifting)
        fits = (list(range(1, n + 1)), sorted(TRI) if n == 3 else None)
        if self.quad and sorted(motors) not in fits:
            raise ValueError(f"--motors needs the numbers 1 to {n}, each once")
        self.motors = motors
        self._many = jax.jit(self._steps, static_argnums=0)

    def set_code(self, ident, changed=None):
        """No flight code of ours here: it runs inside ArduPilot."""

    def set_book(self, book, ident=None):
        """Nor any control setup."""

    def _steps(self, n, given, state, u, trim, key, dt):
        v, env = self._with(given), self.around(given)
        level = "actuators" if self.quad else "torque"
        zero = Command.make(throttle=0.0, arm=1.0)
        cmd = Command(sticks=zero.sticks, mode=zero.mode, trim=trim, aux=zero.aux)

        def body(s, k):
            s, sensed, out = commanded_step(v, env, s, cmd, u, level, k, dt)
            return s, (sensed, out, contact_peaks(out))

        key, sub = jax.random.split(key)
        state, (sensed, outs, peaks) = jax.lax.scan(body, state, jax.random.split(sub, n))
        last = lambda t: jax.tree.map(lambda x: x[-1], t)
        peaks = jax.tree.map(lambda x: jnp.max(x, axis=0), peaks)
        return state, last(outs), peaks, self._values(state, last(sensed)), key

    def _values(self, s, sensed):
        """What ArduPilot wants to know, as one vector."""
        ad = air_data(s.rb, self.env, s.gust)
        eas = jnp.sqrt(2.0 * ad.qbar / RHO0)
        vel = quat_to_dcm(s.rb.quat) @ s.rb.vel
        parts = [s.rb.omega, sensed.accel, s.rb.pos, vel, s.rb.quat, eas[None], sensed.battery]
        return jnp.concatenate(parts)

    def signals(self, pwm) -> np.ndarray:
        """Servo signals [microseconds] as a command: 1000..2000. 0 means that nothing is sent."""
        u = np.zeros(N_OUT, np.float32)
        one = lambda p: min(max((p - 1000) / 1000, 0.0), 1.0)
        first = 4 if self.both else 0  # the lifting motors of a QuadPlane begin at SERVO5
        for i, number in zip(self.lifting, self.motors or (), strict=True):
            u[i] = one(pwm[first + number - 1])
        if self.quad and not self.both:
            return u
        # The usual order of ArduPlane: aileron, elevator, throttle, rudder.
        side = lambda p: 0.0 if p == 0 else min(max((p - 1500) / 500, -1.0), 1.0)
        sticks = side(pwm[0]), side(pwm[1]), side(pwm[3]), one(pwm[2])
        if not self.both:
            u[:4] = sticks
            return u
        v, law = self.vehicle, jax.device_get(self.tune[0])
        lo, hi = np.asarray(v.act_min), np.asarray(v.act_max)
        act = law.zero + law.mix[:, :4] @ np.array(sticks)
        n, k = v.n_surf, v.n_surf + v.n_tilt
        s = np.clip(act[:n], lo[:n], hi[:n])
        u[:n] = np.where(s >= 0, s / hi[:n], -s / lo[:n])
        for j, side_ in enumerate(self.sides):  # SERVO9 left, SERVO10 right: 1000 is up and back
            p = pwm[8 + side_]
            u[n + j] = 1.0 - one(p) if p else np.clip(
                (float(v.tilts.hover[j]) - lo[n + j]) / (hi[n + j] - lo[n + j]), 0, 1)  # fmt: skip
        for i in range(v.n_motors):  # what only pushes: the throttle channel
            if v.forward[i] and not v.lift[i]:
                u[k + i] = sticks[3]
        return u

    @cached_property
    def sides(self) -> list[int]:
        """Per tilt servo 0 for the left one, 1 for the right one."""
        v = self.vehicle
        if not v.n_tilt:
            return []
        y, gain = np.asarray(v.tilts.pivot)[:, 1], np.asarray(v.tilts.gain) != 0
        return [int(y[gain[:, j]].mean() > 0) for j in range(v.n_tilt)]

    def parameters(self) -> list[str]:
        """What ArduPilot has to be told about this aircraft."""
        n = len(self.lifting)
        kind = "" if self.frame_type is None else f"FRAME_TYPE {self.frame_type}"
        if self.quad and not self.both:
            return [f"FRAME_CLASS {1 if n == 4 else 2}", *([kind] if kind else []),
                    "MOT_THST_EXPO 1", "MOT_PWM_MIN 1000", "MOT_PWM_MAX 2000",
                    "SIM_RATE_HZ 800"]  # fmt: skip
        if not self.both:
            return []
        out = ["Q_ENABLE 1", f"Q_FRAME_CLASS {({3: 7, 4: 1}).get(n, 2)}"]
        if n != 3 and kind:
            out.append(f"Q_{kind}")
        out += [f"SERVO{4 + m}_FUNCTION {32 + m}" for m in sorted(self.motors)]
        out += ["Q_M_THST_EXPO 1", "Q_M_PWM_MIN 1000", "Q_M_PWM_MAX 2000"]
        if v := self.vehicle.n_tilt and self.vehicle:
            tilted = np.abs(np.asarray(v.tilts.gain)).sum(1) > 0
            first = v.n_surf + v.n_tilt
            mask = sum(1 << (m - 1) for i, m in zip(self.lifting, self.motors, strict=True)
                       if tilted[i - first])  # fmt: skip
            back = float(np.degrees(np.asarray(v.act_max)[v.n_surf])) - 90
            out += ["Q_TILT_ENABLE 1", "Q_TILT_TYPE 2", f"Q_TILT_MASK {mask}",
                    f"Q_TILT_YAW_ANGLE {back:.0f}",
                    "SERVO9_FUNCTION 75", "SERVO10_FUNCTION 76",
                    *(f"SERVO{i}_{x}" for i in (9, 10)
                      for x in ("MIN 1000", "MAX 2000"))]  # fmt: skip
        return out

    def exchange(self, pwm, rate: float) -> np.ndarray:
        """Advance by one step of ArduPilot. Returns the values of ``_values``."""
        with self.guard:
            n = max(1, math.ceil(self.entry.physics_hz / rate - 1e-6))
            self._follow(self.state.rb.pos)
            u = jnp.asarray(self.signals(pwm))
            dt = jnp.asarray(1.0 / (rate * n), jnp.float32)
            self.state, self._out, peaks, values, self._key = self._many(
                n,
                self.given,
                self.state,
                u,
                jnp.asarray(self.base_trim, jnp.float32),
                self._key,
                dt,
            )
            self._u = u
            peaks, values = jax.device_get((peaks, values))
            old = self._peaks
            self._peaks = peaks if old is None else jax.tree.map(np.maximum, old, peaks)
            return values

    def warmup_steps(self):
        yield from super().warmup_steps()
        off = [1000] * 16 if self.quad and not self.both else [1500, 1500, 1000, 1500] + [0] * 12
        yield lambda: self.exchange(off, 1200.0)
        yield lambda: self.reset(self.spawn)

    def reset(self, spawn: str = "air", start=None) -> dict:
        with self.guard:
            self._out = self._peaks = None
            return super().reset(spawn, start)

    def step(self, control: ControlFrame, frame_dt: float, advance: bool = True) -> dict:
        with self.guard:
            if advance:
                self.pilot = control
            if self._out is None:
                return super().step(ControlFrame(sticks=[0, 0, 0, 0]), frame_dt, advance=False)
            out = dict(self._out)
            if self._peaks is not None:
                out["peaks"], self._peaks = self._peaks, None
            u = np.asarray(self._u)
            shown = [0.0, 0.0, 0.0, float(np.mean(u[self.lifting]))] if self.quad else u[:4]
            frame = self._frame(ControlFrame(sticks=[float(x) for x in shown]), self.state, out)
        frame["code"] = None
        return frame


class SitlSession(LiveSession):
    """The viewer's session while ArduPilot flies. Nothing waits for a pilot: a transmitter or
    keyboard in the viewer is passed on to ArduPilot as its radio, if there is one."""

    def __init__(self, vehicle, motors=None, **kw):
        self.linked = False
        super().__init__(
            vehicle, source_factory=lambda name, hz: SitlSource(lookup(name), hz, motors), **kw
        )

    def spawns(self):
        """On the ground first: ArduPilot has to find out where it is before it can fly."""
        found = super().spawns()
        return sorted(found, key=lambda s: s not in ("floor", "ground", "runway"))

    def effective_control(self):
        self.failsafe = self.hold = False
        return self.control

    def radio(self) -> dict | None:
        """The pilot's controls as radio channels, None while there are none."""
        if self._clock() - self.control_time > FAILSAFE_TIMEOUT:
            return None
        c = self.control
        roll, pitch, yaw, throttle = c.sticks
        both, one = lambda x: round(1500 + 500 * x), lambda x: round(1000 + 1000 * x)
        values = [both(roll), both(pitch), one(throttle), both(yaw), one(0.9 * (c.mode > 0.5)),
                  one(0.9 * (c.aux[3] > 0.5)), one(0.9 * c.code),
                  one(0.9 * (c.aux[2] > 0.5))]  # fmt: skip
        return {f"rc_{i + 1}": v for i, v in enumerate(values)}

    def hello(self):
        return super().hello() | {"setups": [], "setup": ""}

    def tell(self, msg: str):
        self._event(msg)


class Bridge:
    """The conversation with ArduPilot."""

    def __init__(self, session: SitlSession):
        self.session = session
        self.count = -1  # of the last packet
        self.time = 0.0  # [s] never goes back, also when the aircraft is put back
        self.last = b""

    def answer(self, packet: bytes) -> bytes | None:
        """The reply to one packet, None if it isn't one of ArduPilot's."""
        if len(packet) < 8:
            return None
        magic, rate, count = struct.unpack_from("<HHI", packet)
        channels = MAGIC.get(magic)
        if channels is None or len(packet) != 8 + 2 * channels or not rate:
            return None
        if count == self.count and self.last:  # our reply was lost: the same step only once
            return self.last
        session = self.session
        if self.count < 0 or count < self.count:  # ArduPilot was (re)started
            session.reset()
            self.time = 0.0
            session.tell("ArduPilot is connected")
            log.info("ArduPilot is connected, %d steps per second", rate)
        self.count = count
        pwm = struct.unpack_from(f"<{channels}H", packet, 8)
        v = [float(f"{x:.7g}") for x in session.source.exchange(pwm, float(rate))]
        self.time += 1.0 / rate
        out = {
            "timestamp": round(self.time, 7),
            "imu": {"gyro": v[0:3], "accel_body": v[3:6]},
            "position": v[6:9],
            "velocity": v[9:12],
            "quaternion": v[12:16],
            "airspeed": v[16],
        }
        if v[18] > 0:
            out["battery"] = {"voltage": v[18], "current": v[19]}
        radio = session.radio()
        if radio is not None:
            out["rc"] = radio
        # ArduPilot searches the text for names: no spaces.
        self.last = b"\n" + json.dumps(out, separators=(",", ":")).encode() + b"\n"
        return self.last

    def serve(self, sock: socket.socket):
        while True:
            try:
                packet, sender = sock.recvfrom(1024)
            except OSError:  # closed
                return
            try:
                reply = self.answer(packet)
                if reply is not None:
                    sock.sendto(reply, sender)
            except Exception:  # noqa: BLE001 - e.g. another aircraft is being loaded
                log.exception("no answer to ArduPilot")


def start(args) -> SitlSession:
    """Load the aircraft and wait for ArduPilot in the background."""
    host, _, port = args.listen.rpartition(":")
    motors = [int(x) for x in args.motors.split(",")] if args.motors else None
    session = SitlSession(
        args.vehicle,
        motors,
        world=args.world,
        spawn=args.spawn,
        log_dir=args.log_dir,
        record=not args.no_record,
    )
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((host or "127.0.0.1", int(port)))
    print("  loading the aircraft ...", flush=True)
    session.select(args.vehicle, args.spawn)
    src = session.source
    vehicle = "ArduCopter" if src.quad and not src.both else "ArduPlane"
    text = [
        f"\n  Waiting for ArduPilot at {args.listen}. In its folder, start for example\n",
        f"    Tools/autotest/sim_vehicle.py -v {vehicle} --model JSON:127.0.0.1 --console --map",
    ]
    if found := src.parameters():
        text += ["\n  Parameters:", *(f"    {p}" for p in found)]
    print("\n".join(text), flush=True)
    threading.Thread(target=Bridge(session).serve, args=(sock,), daemon=True, name="sitl").start()
    return session
