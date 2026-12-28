"""Live source backed by the differentiable JAX FDM (single env, jit-compiled)."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from ..aircraft import AircraftEntry
from ..fdm.rigid_body import RigidBodyState
from ..fdm.types import Command, Environment
from ..fdm.vehicle import step as fdm_step
from ..fdm.vehicle import substeps
from ..sim.crash import contact_peaks, contact_report
from ..viz.protocol import ControlFrame, VehicleInfo, frame_from_outputs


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
        self._step = jax.jit(lambda s, c, k: substeps(v, env_, s, c, k, dt, n, peaks=contact_peaks))
        # Outputs at the current state (RK4 stage-1 outputs of one step), for reset frames.
        self._peek = jax.jit(lambda s, c, k: fdm_step(v, env_, s, c, k, dt))
        self._key = jax.random.PRNGKey(0)
        self.base_trim = np.zeros(3)
        self._trim_state = None
        self._launch_cache = None
        self._ground_cache = None
        self.state = None
        self.spawn = "air"

    # ------------------------------------------------------------------ spawns
    def _air_state(self):
        if self.entry.kind == "fixed_wing":
            from ..fdm.trim import trim_fixed_wing

            if self._trim_state is None:
                tr = trim_fixed_wing(
                    self.vehicle, self.entry.cruise_speed, self.entry.spawn_altitude, self.env
                )
                self._trim_state = tr.state
                self._trim_cmd = tr.command(self.vehicle)
                self.base_trim = np.asarray(self._trim_cmd.trim)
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

    def warmup(self):
        # Compute every spawn state up front (trim, ground settling) so resets are instant.
        for spawn in self.entry.spawns:
            self.reset(spawn)
        self.reset(self.entry.spawns[0])
        self.step(ControlFrame(), 1.0 / self.frame_hz)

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
            mode=jnp.asarray(c.mode, dtype=jnp.float32),
            trim=jnp.asarray(trim, dtype=jnp.float32),
            aux=jnp.asarray(c.aux, dtype=jnp.float32),
        )

    def step(self, control: ControlFrame, frame_dt: float, advance: bool = True) -> dict:
        cmd = self.make_command(control)
        self._key, k = jax.random.split(self._key)
        if advance:
            self.state, out = self._step(self.state, cmd, k)
        else:
            _, out = self._peek(self.state, cmd, k)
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
        t = float(np.asarray(self.state.t))
        frame = frame_from_outputs(t, rb, out, controls=controls, vid=self.entry.name, extra=extra)
        frame["contact"] = contact_report(peaks, out, self.weight)
        return frame
