"""Live source backed by the differentiable JAX FDM (single env, jit-compiled).

The vehicle is compiled in as a constant, except for the values in ``tune`` (controller gains,
battery drain): those are arguments, so changing them in flight needs no compiling."""

from __future__ import annotations

import dataclasses

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from ..aircraft import AircraftEntry
from ..control.channels import N_FRAME, N_OUT
from ..control.flying import FlightCode
from ..control.loop import closed_step, commanded_step, felt, observe
from ..control.program import CodeError
from ..fdm.models.multirotor import Multirotor
from ..fdm.rigid_body import RigidBodyState
from ..fdm.types import Command, Environment
from ..fdm.vehicle import step as fdm_step
from ..fdm.vehicle import substeps
from ..sim.crash import contact_peaks, contact_report
from ..viz.protocol import ControlFrame, VehicleInfo, frame_from_outputs


def _tunables(v) -> list:
    """The parts of a vehicle that may change in flight."""
    out = [v.gains] if isinstance(v, Multirotor) else []
    b = battery_of(v)
    return out if b is None else [*out, b.drain]


def battery_of(v):
    drive = getattr(v, "supply", None) or getattr(v, "prop", None)
    return getattr(drive, "battery", None)


class FDMSource:
    def __init__(
        self, entry: AircraftEntry, frame_hz: float = 60.0, env: Environment | None = None
    ):
        self.entry = entry
        self.vehicle = entry.build()
        self.env = env if env is not None else Environment.make()
        self.frame_hz = frame_hz
        self.n_sub = max(1, int(round(entry.physics_hz / frame_hz)))
        self.dt = 1.0 / (frame_hz * self.n_sub)
        self.info = VehicleInfo(
            name=entry.name,
            kind=entry.kind,
            title=entry.title,
            visual=entry.visual,
            spawns=list(entry.spawns),
        )
        self.crash_limits = entry.crash
        # Body points for the strike detection (game layer), named like the contacts.
        self.body_points = np.asarray(self.vehicle.contacts.points)
        self.point_names = entry.crash.names if entry.crash else ()
        self.weight = float(self.vehicle.mass) * float(self.env.g)
        v, env_, dt, n = self.vehicle, self.env, self.dt, self.n_sub
        # Contact peaks over the substeps of a frame feed the crash detector (game logic).
        # (With an explicit type: a "weakly typed" default would mean another compilation later.)
        self.tune = jax.tree.map(lambda x: jnp.asarray(x, x.dtype), _tunables(v))
        # The mode lock of a quad is applied to the command, so it may change, too.
        free = dataclasses.replace(v, mode_lock=None) if isinstance(v, Multirotor) else v
        with_ = lambda p: eqx.tree_at(_tunables, free, p) if p else free
        self._step = jax.jit(
            lambda p, s, c, k: substeps(with_(p), env_, s, c, k, dt, n, peaks=contact_peaks)
        )
        # Outputs at the current state (RK4 stage-1 outputs of one step), for reset frames.
        self._peek = jax.jit(lambda p, s, c, k: fdm_step(with_(p), env_, s, c, k, dt))
        self.mode_lock = getattr(v, "mode_lock", None)
        self.endless = False
        self._drain = self.tune[-1] if battery_of(v) is not None else None
        self._key = jax.random.PRNGKey(0)
        self.base_trim = np.zeros(3)
        self._trim_state = None
        self._launch_cache = None
        self._ground_cache = None
        self.state = None
        self.spawn = "air"
        self.code: FlightCode | None = None  # the user's own controller
        self.surroundings = np.zeros(N_FRAME, np.float32)  # for its channels, from the game layer
        self._sensed = None  # what the last step felt; None: flight code hasn't flown yet
        self._with = with_
        self._sense = jax.jit(self._first_look)
        self._chunk = jax.jit(self._commanded, static_argnums=(0, 1))
        self._look = jax.jit(
            lambda p, s, sensed, c, dt_, frame: observe(s, sensed, c, env_, dt_, frame)
        )
        self._closed = None

    def set_controller(self, design):
        """Fly a quad with another controller design (``hangar.controllers``), also in flight."""
        from ..hangar.controllers import LOCK, gains

        self.tune[0] = gains(design, self.vehicle.gains)
        self.mode_lock = LOCK[design.mode]

    # -------------------------------------------------------------- flight code
    def set_code(self, ident: str | None, changed: dict | None = None):
        """Choose the user's own controller for this aircraft, None for the built-in one. It is
        loaded, compiled and tried once here, so nothing has to wait in flight."""
        new = None if ident is None else FlightCode(ident, changed or {}, 1.0 / self.dt)
        old, self.code = self.code, new
        if old is not None:
            old.close()
        self._closed = None
        self._chunk = jax.jit(self._commanded, static_argnums=(0, 1))  # for its rate
        self._warm_code()

    def _warm_code(self):
        c = self.code
        if c is None or c.error is not None or self.state is None:
            return
        kept = self.state, self._key
        c.engage()
        limits, c.realtime = c.realtime, False
        if c.on:
            self._step_code(self.make_command(ControlFrame()), self._key)
        c.realtime = limits
        self.state, self._key = kept
        self._sensed = None
        c.on = c.used = False
        c.busy.clear()

    def _first_look(self, tune, s, cmd, key):
        after, out = fdm_step(self._with(tune), self.env, s, cmd, key, self.dt)
        return felt(s, after, out, self.env, self.dt)

    def _commanded(self, n, level, tune, s, sensed, cmd, u, lock, frame, key):
        """``n`` physics steps under one command, and the channels after them. (Together,
        because every call from Python costs more than the physics in it.)"""
        v = self._with(tune)
        key, *keys = jax.random.split(key, n + 1)

        def body(carry, k):
            s, _ = carry
            s, sensed, out = commanded_step(v, self.env, s, cmd, u, level, k, self.dt, lock)
            return (s, sensed), (out, contact_peaks(out))

        (s, sensed), (outs, peaks) = jax.lax.scan(body, (s, sensed), jnp.stack(keys))
        out = jax.tree.map(lambda x: x[-1], outs)
        out["peaks"] = jax.tree.map(lambda x: jnp.max(x, axis=0), peaks)
        look = observe(s, sensed, cmd, self.env, self.code.every * self.dt, frame)
        return s, sensed, out, look, key

    def _jax_frame(self, controller, tune, s, sensed, memory, u, debug, k, cmd, frame, lock, key):
        """One frame with a JAX controller in the loop."""
        v, every = self._with(tune), self.code.every
        xs = (k + jnp.arange(self.n_sub), jax.random.split(key, self.n_sub))

        def body(carry, x):
            carry, (_, _, out) = closed_step(
                v, self.env, controller, every, self.dt, frame, carry, (x[0], cmd, x[1]), lock
            )
            return carry, (out, contact_peaks(out))

        carry, (outs, peaks) = jax.lax.scan(body, (s, sensed, memory, u, debug), xs)
        out = jax.tree.map(lambda x: x[-1], outs)
        out["peaks"] = jax.tree.map(lambda x: jnp.max(x, axis=0), peaks)
        return carry, out

    def _step_code(self, cmd: Command, key) -> dict:
        """One frame flown by the flight code. If it fails, the built-in controller flies the
        rest of the frame with the pilot's sticks."""
        c = self.code
        if self._sensed is None:  # it takes over now
            self._sensed = self._sense(self.tune, self.state, cmd, key)
            self._k, self._u = 0, jnp.zeros(N_OUT)
            if c.jax is not None:
                self._memory, self._debug = c.jax.init(), jnp.zeros(len(c.names))
        lock = None if self.mode_lock is None else jnp.asarray(self.mode_lock, jnp.float32)
        if c.jax is not None:
            return self._step_jax(cmd, lock, key)
        left, peaks, level, out = self.n_sub, None, c.level, None
        frame = jnp.asarray(self.surroundings)
        look = self._look(self.tune, self.state, self._sensed, cmd, c.every * self.dt, frame)
        while left:
            if self._k % c.every == 0 and c.on:
                try:
                    self._u = c.ask(np.asarray(look))
                except CodeError as e:
                    c.fail(str(e))
                    level = "sticks"
                    self._u = np.zeros(N_OUT, np.float32)
                    self._u[:5] = [*np.asarray(cmd.sticks), float(cmd.mode)]
            n = min(left, c.every - self._k % c.every) if c.on else left
            self.state, self._sensed, out, look, key = self._chunk(
                n, level, self.tune, self.state, self._sensed, cmd, self._u, lock, frame, key
            )
            pk = out.pop("peaks")
            pk = jax.device_get(pk)
            peaks = pk if peaks is None else jax.tree.map(np.maximum, peaks, pk)
            self._k, left = self._k + n, left - n
        out["peaks"] = peaks
        return out

    def _step_jax(self, cmd, lock, key):
        c = self.code
        before = self.state
        if self._closed is None:
            self._closed = eqx.filter_jit(self._jax_frame)
        try:
            carry, out = self._closed(
                c.jax, self.tune, self.state, self._sensed, self._memory, self._u, self._debug,
                jnp.asarray(self._k % c.every), cmd, jnp.asarray(self.surroundings), lock, key,
            )  # fmt: skip
            self.state, self._sensed, self._memory, self._u, self._debug = carry
            u, c.debug = np.asarray(self._u), np.asarray(self._debug)
            if not np.isfinite(u).all():
                raise CodeError("the command is not a number")
        except Exception as e:  # noqa: BLE001 - whatever the controller does while it is traced
            c.fail(str(e) if isinstance(e, CodeError) else f"{type(e).__name__}: {e}"[:2000])
            self.state = before
            self.state, out = self._step(self.tune, before, cmd, key)
        self._k += self.n_sub
        return out

    def set_endless(self, endless: bool):
        """A battery that never empties. The voltage still sags under load."""
        self.endless = bool(endless)
        if battery_of(self.vehicle) is not None:
            self.tune[-1] = jnp.zeros_like(self.tune[-1]) if endless else self._drain

    # ------------------------------------------------------------------ spawns
    def _air_state(self):
        if self.entry.kind == "fixed_wing":
            from ..fdm.trim import trim_fixed_wing

            if self._trim_state is None:
                e = self.entry
                tr = trim_fixed_wing(
                    self.vehicle, e.trim_speed or e.cruise_speed, e.spawn_altitude, self.env
                )
                if e.trim_speed and float(tr.residual_norm) > 0.05:  # too slow or too fast for it
                    tr = trim_fixed_wing(self.vehicle, e.cruise_speed, e.spawn_altitude, self.env)
                self._trim_state = tr.state
                self._trim_cmd = tr.command(self.vehicle)
                # Added to the sticks, so that centred ones fly level at this speed. Nothing, if
                # the zero-points of the surfaces were set by hand.
                own = getattr(self.vehicle, "surface_zero", None) is not None
                self.base_trim = np.zeros(3) if own else np.asarray(self._trim_cmd.trim)
            return self._trim_state
        # multirotor: hover
        return self.vehicle.hover_state(self.entry.spawn_altitude)

    def _launch_state(self):
        """Hand launch: wings level, trimmed at ``launch_speed`` and ``launch_height``."""
        if self._launch_cache is None:
            from ..fdm.trim import trim_fixed_wing

            e = self.entry
            tr = trim_fixed_wing(self.vehicle, e.launch_speed, e.launch_height, self.env)
            self._launch_cache = tr.state
        return self._launch_cache

    def _ground_state(self):
        if self._ground_cache is None:
            self._ground_cache = self._settle_on_ground()
        return self._ground_cache

    def _settle_on_ground(self):
        """Place the lowest contact point on the ground and let the vehicle settle (2 s,
        brakes on, disarmed). Deterministic, so it is computed once and cached."""
        v = self.vehicle
        pts = np.asarray(v.contacts.points)
        z0 = -float(np.max(pts[:, 2]))  # lowest contact point just touching
        rb = RigidBodyState.make(pos=(0.0, 0.0, z0))
        ext = v.idle_ext() if hasattr(v, "idle_ext") else None
        s = v.make_state(rb, ext=ext)
        cmd = Command.make(throttle=0.0, brake=1.0, arm=0.0)
        settle = jax.jit(
            lambda s_: substeps(v, self.env, s_, cmd, self._key, self.dt, int(2.0 / self.dt))
        )
        s, _ = settle(s)
        rb = eqx.tree_at(lambda r: (r.vel, r.omega), s.rb, (jnp.zeros(3), jnp.zeros(3)))
        return eqx.tree_at(lambda s_: (s_.rb, s_.t), s, (rb, jnp.zeros(())))

    def warmup_steps(self):
        """Everything that is compiled or computed once, in parts between which the loading can be
        given up: every spawn state (trim, ground settling), so resets are instant, and a step."""
        for spawn in (*self.entry.spawns, self.entry.spawns[0]):
            yield lambda spawn=spawn: self.reset(spawn)
        yield lambda: self.step(ControlFrame(), 1.0 / self.frame_hz)

    def warmup(self):
        for step in self.warmup_steps():
            step()

    def _floor_state(self, start):
        """Resting on the ground at a place, turned to a heading."""
        (north, east, _), heading = start
        s = self._ground_state()
        return self._placed(s, ((north, east, s.rb.pos[2]), heading))

    @staticmethod
    def _placed(s, start):
        """A state moved to a position and turned to a heading."""
        pos, heading = start
        half = 0.5 * heading
        w, x, y, z = s.rb.quat
        c, d = jnp.cos(half), jnp.sin(half)  # q_heading * q: a turn about the vertical
        quat = jnp.stack([c * w - d * z, c * x - d * y, c * y + d * x, c * z + d * w])
        pos = jnp.asarray(pos, dtype=s.rb.pos.dtype)
        return eqx.tree_at(lambda s_: (s_.rb.pos, s_.rb.quat), s, (pos, quat))

    def reset(self, spawn: str = "air", start=None) -> dict:
        if spawn in ("gate", "floor") and start is not None:
            self.spawn = spawn
        else:
            self.spawn = spawn if spawn in self.entry.spawns else self.entry.spawns[0]
        if self.spawn == "gate":
            self.state = self._placed(self._air_state(), start)  # trimmed flight or hover
        elif self.spawn == "floor":
            self.state = self._floor_state(start)
        elif self.spawn == "air":
            self.state = self._air_state()
        elif self.spawn == "launch":
            self.state = self._launch_state()
        else:
            self.state = self._ground_state()
        self.state = eqx.tree_at(lambda s: s.t, self.state, jnp.zeros(()))
        self._sensed = None
        if self.code is not None:
            stamp = self.code.stamp
            self.code.reset()
            if self.code.stamp != stamp:  # another version of the file
                self._closed = None
                self._chunk = jax.jit(self._commanded, static_argnums=(0, 1))
                self._warm_code()
        return self.step(ControlFrame(sticks=[0, 0, 0, 0]), 0.0, advance=False)

    # -------------------------------------------------------------------- step
    def make_command(self, c: ControlFrame) -> Command:
        trim = self.base_trim + np.asarray(c.trim, dtype=float)
        return Command(
            sticks=jnp.asarray(c.sticks, dtype=jnp.float32),
            mode=jnp.asarray(c.mode if self.mode_lock is None else self.mode_lock, jnp.float32),
            trim=jnp.asarray(trim, dtype=jnp.float32),
            aux=jnp.asarray(c.aux, dtype=jnp.float32),
        )

    def step(self, control: ControlFrame, frame_dt: float, advance: bool = True) -> dict:
        cmd = self.make_command(control)
        self._key, k = jax.random.split(self._key)
        code = self.code
        if advance and code is not None:
            wanted = control.code and code.error is None
            if wanted and not code.on:
                self._sensed = None
                code.engage()
            elif not wanted:
                code.on = False
        if advance and code is not None and code.on:
            out = self._step_code(cmd, k)
        elif advance:
            self.state, out = self._step(self.tune, self.state, cmd, k)
        else:
            _, out = self._peek(self.tune, self.state, cmd, k)
        frame = self._frame(control, self.state, out)
        frame["code"] = None if code is None else code.flag()
        return frame

    def _frame(self, control: ControlFrame, state, out) -> dict:
        """The message for the viewer."""
        rb, t, out = jax.device_get((state.rb, state.t, out))
        peaks = out.pop("peaks", None) or contact_peaks(out)
        controls = {
            "sticks": [float(x) for x in control.sticks],
            # the flight controller's effective mode (a vehicle may lock it)
            "mode": float(np.asarray(out.get("mode", control.mode))),
            "throttle": float(np.asarray(out.get("throttle", control.sticks[3]))),
        }
        if "surfaces" in out:
            controls["surfaces"] = [float(x) for x in np.asarray(out["surfaces"])]
        if "motor_speed" in out:
            controls["motors"] = [float(x) for x in np.asarray(out["motor_speed"])]
        extra = {}
        for k_ in ("prop_speed", "gear_load", "thrust"):
            if k_ in out:
                extra[k_] = float(np.asarray(out[k_]))
        if "battery" in out:  # charge [0..1], voltage, current
            extra["battery"] = [round(float(x), 4) for x in np.asarray(out["battery"])]
            extra["endless"] = self.endless
        frame = frame_from_outputs(
            float(t), rb, out, controls=controls, vid=self.entry.name, extra=extra
        )
        frame["contact"] = contact_report(peaks, out, self.weight)
        return frame
