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

    def set_controller(self, design):
        """Fly a quad with another controller design (``hangar.controllers``), also in flight."""
        from ..hangar.controllers import LOCK, gains

        self.tune[0] = gains(design, self.vehicle.gains)
        self.mode_lock = LOCK[design.mode]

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

    def _gate_state(self, start):
        """Trimmed flight (or hover) placed at a position and turned to a heading."""
        pos, heading = start
        s = self._air_state()
        half = 0.5 * heading
        w, x, y, z = s.rb.quat
        c, d = jnp.cos(half), jnp.sin(half)  # q_heading * q: a turn about the vertical
        quat = jnp.stack([c * w - d * z, c * x - d * y, c * y + d * x, c * z + d * w])
        pos = jnp.asarray(pos, dtype=s.rb.pos.dtype)
        return eqx.tree_at(lambda s_: (s_.rb.pos, s_.rb.quat), s, (pos, quat))

    def reset(self, spawn: str = "air", start=None) -> dict:
        if spawn == "gate" and start is not None:
            self.spawn = "gate"
        else:
            self.spawn = spawn if spawn in self.entry.spawns else self.entry.spawns[0]
        if self.spawn == "gate":
            self.state = self._gate_state(start)
        elif self.spawn == "air":
            self.state = self._air_state()
        elif self.spawn == "launch":
            self.state = self._launch_state()
        else:
            self.state = self._ground_state()
        self.state = eqx.tree_at(lambda s: s.t, self.state, jnp.zeros(()))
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
        if advance:
            self.state, out = self._step(self.tune, self.state, cmd, k)
        else:
            _, out = self._peek(self.tune, self.state, cmd, k)
        rb, out = jax.device_get((self.state.rb, out))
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
        t = float(np.asarray(self.state.t))
        frame = frame_from_outputs(t, rb, out, controls=controls, vid=self.entry.name, extra=extra)
        frame["contact"] = contact_report(peaks, out, self.weight)
        return frame
