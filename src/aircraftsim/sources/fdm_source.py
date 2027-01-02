"""Live source backed by the differentiable JAX FDM (single env, jit-compiled).

The vehicle is compiled in as a constant, except for the values in ``tune`` (the control setup as
numbers, battery drain) and the ground around the aircraft: those are arguments, so changing them
in flight needs no compiling.
Control setups: docs/concepts/control-setups.md."""

from __future__ import annotations

import dataclasses
import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from ..aircraft import AircraftEntry
from ..control.channels import N_FRAME, N_OUT
from ..control.flying import FlightCode, FlightDiagram
from ..control.loop import closed_step, commanded_step, felt, observe
from ..control.program import CodeError
from ..fdm.models.airframe import FUNCTIONS, N_AUX, Airframe
from ..fdm.models.multirotor import Multirotor
from ..fdm.rigid_body import RigidBodyState
from ..fdm.terrain import Terrain
from ..fdm.types import Command, Environment
from ..fdm.vehicle import step as fdm_step
from ..fdm.vehicle import substeps
from ..hangar import setups
from ..sim.crash import contact_peaks, contact_report
from ..sim.obstacles import body_to_ned
from ..viz.protocol import ControlFrame, VehicleInfo, frame_from_outputs
from .outside import OutsideFlight

WINDOW = 64  # points along each side of the piece of ground that the physics gets
GRID = 0.5  # [m] between them, for aircraft of up to 12 m; larger ones get a coarser grid
PER_FRAME = 3.0  # [m] the farthest an aircraft flies in one frame


def _tunables(v) -> list:
    """The parts of a vehicle that may change in flight."""
    b = battery_of(v)
    return [v.law if isinstance(v, Airframe) else v.gains, *([] if b is None else [b.drain])]


def battery_of(v):
    drive = getattr(v, "supply", None) or getattr(v, "prop", None)
    return getattr(drive, "battery", None)


class FDMSource:
    def __init__(
        self, entry: AircraftEntry, frame_hz: float = 60.0, env: Environment | None = None
    ):
        self.entry = entry
        self.vehicle = entry.build()
        #: As its parts make it, before any control setup.
        self.base = entry.extra.get("base", self.vehicle)
        self.outputs = entry.extra.get("outputs") or setups.plain_outputs(self.vehicle)
        self.env = env if env is not None else Environment.make()
        self.frame_hz = frame_hz
        self.n_sub = max(1, int(round(entry.physics_hz / frame_hz)))
        self.dt = 1.0 / (frame_hz * self.n_sub)
        self.info = VehicleInfo(
            name=entry.name,
            kind=entry.kind,
            hovers=entry.hovers,
            glides=entry.glides,
            title=entry.title,
            visual=entry.visual,
            spawns=list(entry.spawns),
        )
        self.crash_limits = entry.crash
        # Body points for the strike detection (game layer), named like the contacts.
        self.body_points = np.asarray(self.vehicle.contacts.points)
        self.point_names = entry.crash.names if entry.crash else ()
        self.weight = float(self.vehicle.mass) * float(self.env.g)
        #: The landscape (``sim.solid.Land``), None: flat ground. ``terrain``: the piece of it
        #: around the aircraft, or flat ground in the same shape.
        self.land = None
        self._reach = float(np.linalg.norm(self.body_points[:, :2], axis=1).max(initial=0.0))
        self._grid = GRID * max(1.0, self._reach / 6.0)
        self._flat = self.terrain = Terrain.flat(n=WINDOW)
        self._middle = None  # of this piece
        v, dt, n = self.vehicle, self.dt, self.n_sub
        # Contact peaks over the substeps of a frame feed the crash detector (game logic).
        # (With an explicit type: a "weakly typed" default would mean another compilation later.)
        self.tune = jax.tree.map(lambda x: jnp.asarray(x, x.dtype), _tunables(v))
        # The mode lock of a quad is applied to the command, so it may change, too.
        free = dataclasses.replace(v, mode_lock=None) if isinstance(v, Multirotor) else v
        # What every compiled function gets first: ``given``, the pair (tune, terrain).
        with_ = lambda p: eqx.tree_at(_tunables, free, p[0]) if p[0] else free
        around = self.around
        self._step = jax.jit(
            lambda p, s, c, k: substeps(with_(p), around(p), s, c, k, dt, n, peaks=contact_peaks)
        )
        # Outputs at the current state (RK4 stage-1 outputs of one step), for reset frames.
        self._peek = jax.jit(lambda p, s, c, k: fdm_step(with_(p), around(p), s, c, k, dt))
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
        self.book: setups.Book | None = None  # control setups; None: as the vehicle was built
        self.setup = ""  # the one that flies
        self.codes: dict[str, FlightCode] = {}  # of the setups with own code
        self._warm: set[tuple] = set()
        self.code: FlightCode | None = None  # the one of the setup that flies
        self.surroundings = np.zeros(N_FRAME, np.float32)  # for its channels, from the game layer
        #: time before the last frame and the signals of a diagram in each of its physics steps
        self.seen = None
        self._sensed = None  # what the last step felt; None: flight code hasn't flown yet
        self._with = with_
        self._sense = jax.jit(self._first_look)
        self._chunk = jax.jit(self._commanded, static_argnums=0)
        self._look = jax.jit(
            lambda p, s, sensed, c, dt_, frame: observe(s, sensed, c, around(p), dt_, frame)
        )
        self._closed = eqx.filter_jit(self._jax_frame)
        self._outside: dict[int, OutsideFlight] = {}  # for diagrams with programs outside of it

    # ----------------------------------------------------------------- ground
    @property
    def given(self) -> tuple:
        return self.tune, self.terrain

    def around(self, given) -> Environment:
        """The environment with the ground around the aircraft."""
        return dataclasses.replace(self.env, terrain=given[1])

    def stand_on(self, land):
        """The ground from now on: a landscape, or None for flat ground at height 0."""
        if land is not self.land:
            self.land, self._middle, self.terrain = land, None, self._flat

    def _follow(self, pos):
        """Keep the piece of ground around the aircraft. Its points lie on a fixed grid, so a new
        piece has the same heights where it overlaps the old one."""
        if self.land is None:
            return
        at = np.asarray(pos, float)[:2]
        if not np.isfinite(at).all():
            return
        room = (WINDOW / 2 - 2) * self._grid - self._reach - PER_FRAME
        if self._middle is not None and np.abs(at - self._middle).max() <= room:
            return
        first = np.round(at / self._grid).astype(int) - WINDOW // 2
        n, e = (first[:, None] + np.arange(WINDOW)) * self._grid
        z = -self.land.heights(n[:, None], e[None])
        self._middle = (first + WINDOW // 2) * self._grid
        f = lambda x: jnp.asarray(x, jnp.float32)
        self.terrain = Terrain(f(z), f(first * self._grid), f(self._grid))

    # ----------------------------------------------------------- control setups
    def set_book(self, book: setups.Book, ident: str | None = None):
        """The control setups of the aircraft and the one that flies, None: the one that flew, or
        the default. Own code is loaded, compiled and tried once here, so that nothing has to wait
        when the setup is changed in flight. Values may change in flight, too."""
        self.book = book
        wanted = {s.id: s for s in book.setups if s.kind in ("code", "diagram")}
        file = lambda s: s.controller if s.kind == "code" else s.diagram
        for k in [k for k in self.codes if k not in wanted or
                  self.codes[k].ident != file(wanted[k])]:  # fmt: skip
            self.codes.pop(k).close()
        for k, s in wanted.items():
            if k not in self.codes:
                self.codes[k] = self._load_code(s)
                self._warm_code(self.codes[k])
                continue
            code = self.codes[k]
            if s.kind == "diagram" and code.outdated():  # it was changed on the canvas
                flies, code.changed = code.on, dict(s.values)
                same = code.jax is not None and code.jax.plan
                code.load()
                if code.jax is not None and code.jax.plan is same:
                    code.on = code.used = flies  # only numbers: it flies on
                else:
                    self._sensed = None if code is self.code else self._sensed
                    self._warm_code(code)
                continue
            for name in {*code.changed, *s.values}:
                start = next((p["value"] for p in code.params if p["name"] == name), None)
                value = s.values.get(name, start)
                if value is not None and value != code.changed.get(name, start):
                    code.set(name, value)
            code.changed = dict(s.values)
        self.fly_setup(ident or self.setup)

    def _load_code(self, s) -> FlightCode:
        if s.kind == "code":
            return FlightCode(s.controller, s.values, 1.0 / self.dt)
        names = [o["name"] for o in self.outputs]
        return FlightDiagram(s.diagram, s.values, 1.0 / self.dt, names)

    def fly_setup(self, ident: str) -> str:
        """Change over to another control setup, also in flight. Unknown: the default one."""
        setup = self.book.get(ident)
        v = self.vehicle
        if isinstance(v, Airframe):
            law = setups.law(self.book, setup, self.base, self.outputs)
            law = dataclasses.replace(law, zero=law.zero + self._zero())
        else:
            law = setups.gains(self.book, setup, v)
            self.mode_lock = setups.lock(self.book, setup, isinstance(v, Multirotor))
            if self.mode_lock is None:  # the quads for one mode, written in Python
                self.mode_lock = getattr(v, "mode_lock", None)
        self.tune[0] = jax.tree.map(lambda x, old: jnp.asarray(x, old.dtype), law, self.tune[0])
        self._use_code(self.codes.get(setup.id))
        self.setup = setup.id
        return setup.id

    def _use_code(self, code: FlightCode | None):
        if code is self.code:
            return
        if self.code is not None:
            self.code.on = False
        self.code, self._sensed = code, None

    def _zero(self):
        """Deflections with centred sticks that let it fly level at its trim speed. In the
        zero-points instead of the sticks they are the same for every setup."""
        if not self.entry.glides or self.entry.extra.get("own_zero"):
            return 0.0
        trim = np.zeros(len(FUNCTIONS), np.float32)
        trim[:3] = np.asarray(self._trimmed()[1].trim)
        return self.base.law.mix @ trim

    # -------------------------------------------------------------- flight code
    def set_code(self, ident: str | None, changed: dict | None = None):
        """Fly one file besides the control setups, None: without it."""
        old = self.codes.pop("", None)
        if old is not None:
            old.close()
        if ident is None:
            self._use_code(self.codes.get(self.setup))
            return
        code = self.codes[""] = FlightCode(ident, changed or {}, 1.0 / self.dt)
        self._use_code(code)
        self._warm_code(code)

    def reload(self, ident: str):
        """The file of a setup again, whatever has changed."""
        code = self.codes[ident]
        code.load()
        self._warm_code(code)

    def adopt(self, entry: AircraftEntry):
        """The same aircraft with other texts or control setups."""
        self.entry = entry
        self.info = self.info.model_copy(update={"title": entry.title})

    def close(self):
        for c in self.codes.values():
            c.close()

    def _warm_code(self, c: FlightCode):
        if c.error is not None or self.state is None:
            return
        before, self.code = self.code, c
        kept = self.state, self._key, self._sensed
        self._sensed = None
        c.engage()
        limits, c.realtime = c.realtime, False
        if c.on:
            self._step_code(self.make_command(ControlFrame()), self._key)
        c.realtime = limits
        self.state, self._key, self._sensed = kept
        c.on = c.used = False
        c.busy.clear()
        self.code = before

    def _first_look(self, given, s, cmd, key):
        after, out = fdm_step(self._with(given), self.around(given), s, cmd, key, self.dt)
        return felt(s, after, out, self.env, self.dt)

    def _commanded(self, level, n, every, given, s, sensed, cmd, u, lock, frame, key):
        """``n`` physics steps under one command, and the channels after them. (Together, because
        every call from Python costs more than the physics in it.) ``n`` is an ordinary number for
        the compiler: with rates that don't fit into a frame it changes from call to call."""
        v, env = self._with(given), self.around(given)

        def one(s, k):
            s, sensed, out = commanded_step(v, env, s, cmd, u, level, k, self.dt, lock)
            return s, sensed, out, contact_peaks(out)

        def body(_, carry):
            s, _, _, peaks, key = carry
            key, k = jax.random.split(key)
            s, sensed, out, new = one(s, k)
            return s, sensed, out, jax.tree.map(jnp.maximum, peaks, new), key

        like = jax.eval_shape(one, s, key)
        blank = jax.tree.map(lambda x: jnp.zeros(x.shape, x.dtype), like[2])
        least = jax.tree.map(lambda x: jnp.full(x.shape, -jnp.inf, x.dtype), like[3])
        s, sensed, out, peaks, key = jax.lax.fori_loop(0, n, body, (s, sensed, blank, least, key))
        out["peaks"] = peaks
        return s, sensed, out, observe(s, sensed, cmd, env, every * self.dt, frame), key

    def _jax_frame(
        self, controller, every, given, s, sensed, memory, u, debug, k, cmd, frame, lock, key
    ):
        """One frame with a JAX controller in the loop. ``seen``: its signals in every step."""
        v, env = self._with(given), self.around(given)
        xs = (k + jnp.arange(self.n_sub), jax.random.split(key, self.n_sub))

        def body(carry, x):
            carry, (_, _, out) = closed_step(
                v, env, controller, every, self.dt, frame, carry, (x[0], cmd, x[1]), lock
            )
            return carry, (out, contact_peaks(out), carry[4])

        carry, (outs, peaks, seen) = jax.lax.scan(body, (s, sensed, memory, u, debug), xs)
        out = jax.tree.map(lambda x: x[-1], outs)
        out["peaks"] = jax.tree.map(lambda x: jnp.max(x, axis=0), peaks)
        return carry, out, seen

    def _step_code(self, cmd: Command, key) -> dict:
        """One frame flown by the flight code. If it fails, the built-in controller flies the
        rest of the frame with the pilot's sticks."""
        c = self.code
        if self._sensed is None:  # it takes over now
            self._sensed = self._sense(self.given, self.state, cmd, key)
            self._k, self._u = 0, jnp.zeros(N_OUT)
            if c.jax is not None:
                self._memory, self._debug = c.jax.init(), jnp.zeros(len(c.names))
        lock = None if self.mode_lock is None else jnp.asarray(self.mode_lock, jnp.float32)
        if c.jax is not None:
            return self._step_jax(cmd, lock, key)
        left, peaks, level, out = self.n_sub, None, c.level, None
        frame = jnp.asarray(self.surroundings)
        look = self._look(self.given, self.state, self._sensed, cmd, c.every * self.dt, frame)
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
                level, n, c.every, self.given, self.state, self._sensed, cmd, self._u, lock,
                frame, key,
            )  # fmt: skip
            pk = out.pop("peaks")
            pk = jax.device_get(pk)
            peaks = pk if peaks is None else jax.tree.map(np.maximum, peaks, pk)
            self._k, left = self._k + n, left - n
        out["peaks"] = peaks
        return out

    def _step_jax(self, cmd, lock, key):
        c = self.code
        before = self.state
        try:
            if c.jax.outside:
                carry, out, seen = self._fly_outside(c, cmd, key)
            else:
                carry, out, seen = self._closed(
                    c.jax, c.every, self.given, self.state, self._sensed, self._memory, self._u,
                    self._debug, jnp.asarray(self._k % c.every), cmd,
                    jnp.asarray(self.surroundings), lock, key,
                )  # fmt: skip
            new_u = np.asarray(carry[3])  # waits for programs outside of JAX
            if text := c.trouble():
                raise CodeError(text)
            self.state, self._sensed, self._memory, self._u, self._debug = carry
            c.debug = np.asarray(self._debug)
            if not np.isfinite(new_u).all():
                raise CodeError("the command is not a number")
            self.seen = before.t, seen
        except Exception as e:  # noqa: BLE001 - whatever the controller does while it is traced
            c.fail(str(e) if isinstance(e, CodeError) else f"{type(e).__name__}: {e}"[:2000])
            self.state = before
            self.state, out = self._step(self.given, before, cmd, key)
        self._k += self.n_sub
        return out

    def signals(self, displays: list[dict]) -> tuple[np.ndarray, list[np.ndarray]] | None:
        """What some displays showed in every physics step of the last frame: times, and per
        display (steps, values). None: the diagram didn't fly."""
        if self.seen is None:
            return None
        t0, seen = jax.device_get(self.seen)
        t = float(t0) + self.dt * np.arange(len(seen))
        return t, [seen[:, d["at"] : d["at"] + d["n"]] for d in displays]

    def _fly_outside(self, c: FlightDiagram, cmd, key):
        now = (self.state, self._sensed, self._memory, self._u, self._debug)
        given = (eqx.filter(c.jax, eqx.is_array), self.given, cmd, jnp.asarray(self.surroundings),
                 key)  # fmt: skip
        flight = self._outside.get(id(c.jax.plan))
        if flight is None:
            alive = {id(getattr(x.jax, "plan", None)) for x in self.codes.values()}
            self._outside = {k: v for k, v in self._outside.items() if k in alive}
            flight = self._outside[id(c.jax.plan)] = OutsideFlight(self, c, now, given)
        return flight.frame(c, now, given, self._k, self.n_sub)

    def set_endless(self, endless: bool):
        """A battery that never empties. The voltage still sags under load."""
        self.endless = bool(endless)
        if battery_of(self.vehicle) is not None:
            self.tune[-1] = jnp.zeros_like(self.tune[-1]) if endless else self._drain

    # ------------------------------------------------------------------ spawns
    def _air_state(self):
        if self.entry.hovers:
            return self.vehicle.hover_state(self.entry.spawn_altitude)
        return self._trimmed()[0]

    def _trimmed(self):
        """Level flight at the trim speed: state and command (sticks centred, with trim)."""
        if self._trim_state is None:
            from ..fdm.trim import trim_fixed_wing

            e, v = self.entry, self.base
            tr = trim_fixed_wing(v, e.trim_speed or e.cruise_speed, e.spawn_altitude, self.env)
            if e.trim_speed and float(tr.residual_norm) > 0.05:  # too slow or too fast for it
                tr = trim_fixed_wing(v, e.cruise_speed, e.spawn_altitude, self.env)
            self._trim_state, self._trim_cmd = tr.state, tr.command(v)
            if isinstance(v, Airframe):  # into the zero-points, see ``_zero``
                law = self.tune[0]
                self.tune[0] = dataclasses.replace(
                    law, zero=jnp.asarray(law.zero + self._zero(), law.zero.dtype)
                )
            else:  # added to the sticks, so that centred ones fly level at this speed
                self.base_trim = np.asarray(self._trim_cmd.trim)
        return self._trim_state, self._trim_cmd

    def _launch_state(self):
        """Hand launch: wings level, trimmed at ``launch_speed`` and ``launch_height``."""
        if self._launch_cache is None:
            from ..fdm.trim import trim_fixed_wing

            e = self.entry
            tr = trim_fixed_wing(self.base, e.launch_speed, e.launch_height, self.env)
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
        """Resting on the ground at a place, turned to a heading. On a slope it leans with it."""
        (north, east, _), heading = start
        s = self._ground_state()
        s = self._placed(s, ((north, east, s.rb.pos[2]), heading))
        if self.land is None:
            return s
        points = self.body_points
        flat = points @ body_to_ned(s.rb.quat).T
        sunk = float(s.rb.pos[2]) + flat[:, 2].max()  # how deep the lowest point stands in it
        feet = flat[flat[:, 2] > flat[:, 2].max() - 0.05 * max(self._reach, 0.1)]
        rise = self.land.slope(north, east, max(float(np.abs(feet[:, :2]).max()), 0.3))
        up = np.array([-rise[0], -rise[1], -1.0]) / math.sqrt(1 + rise @ rise)  # of the slope
        # The shortest turn from straight up to there: 1 + cos, and the axis between both.
        turn = np.array([1 - up[2], up[1], -up[0], 0.0])
        s = self._turned(s, turn / np.linalg.norm(turn))
        place = points @ body_to_ned(s.rb.quat).T
        ground = -self.land.heights(north + place[:, 0], east + place[:, 1])
        down = sunk + float((ground - place[:, 2]).min())
        return eqx.tree_at(lambda s_: s_.rb.pos, s, s.rb.pos.at[2].set(down))

    @staticmethod
    def _turned(s, q):
        """A state turned about its CG, by a quaternion in NED."""
        a, b, c, d = (float(x) for x in q)
        w, x, y, z = s.rb.quat
        quat = jnp.stack(
            [
                a * w - b * x - c * y - d * z,
                a * x + b * w + c * z - d * y,
                a * y - b * z + c * w + d * x,
                a * z + b * y - c * x + d * w,
            ]
        )
        return eqx.tree_at(lambda s_: s_.rb.quat, s, quat)

    def _above(self, s, start):
        """A state over flat ground, moved to another place."""
        if start is None:
            return s
        (north, east, down), heading = start
        return self._placed(s, ((north, east, down + s.rb.pos[2]), heading))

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
        """``start``: position [NED] and heading. For a start in the gate the place of the
        aircraft, for all others the ground below it (default: the origin, to the north)."""
        if spawn in ("gate", "floor") and start is not None:
            self.spawn = spawn
        else:
            self.spawn = spawn if spawn in self.entry.spawns else self.entry.spawns[0]
        if self.spawn == "gate":
            self.state = self._placed(self._air_state(), start)  # trimmed flight or hover
        elif self.spawn == "floor":
            self.state = self._floor_state(start)
        elif self.spawn == "air":
            self.state = self._above(self._air_state(), start)
        elif self.spawn == "launch":
            self.state = self._above(self._launch_state(), start)
        else:
            self.state = self._ground_state() if start is None else self._floor_state(start)
        self.state = eqx.tree_at(lambda s: s.t, self.state, jnp.zeros(()))
        self._sensed = None
        for code in self.codes.values():
            stamp = code.stamp
            code.reset()
            if code.stamp != stamp or id(code) not in self._warm:  # another version of the file
                self._warm_code(code)
                self._warm.add(id(code))
        return self.step(ControlFrame(sticks=[0, 0, 0, 0]), 0.0, advance=False)

    # -------------------------------------------------------------------- step
    def make_command(self, c: ControlFrame) -> Command:
        trim = self.base_trim + np.asarray(c.trim, dtype=float)
        return Command(
            sticks=jnp.asarray(c.sticks, dtype=jnp.float32),
            mode=jnp.asarray(c.mode if self.mode_lock is None else self.mode_lock, jnp.float32),
            trim=jnp.asarray(trim, dtype=jnp.float32),
            aux=jnp.asarray([*c.aux, *[0.0] * N_AUX][:N_AUX], dtype=jnp.float32),
        )

    def step(self, control: ControlFrame, frame_dt: float, advance: bool = True) -> dict:
        self.seen = None
        self._follow(self.state.rb.pos)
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
            self.state, out = self._step(self.given, self.state, cmd, k)
        else:
            _, out = self._peek(self.given, self.state, cmd, k)
        frame = self._frame(control, self.state, out)
        frame["code"] = None if code is None else code.flag()
        frame["setup"] = self.setup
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
        if np.size(out.get("tilts", ())):
            controls["tilts"] = [float(x) for x in np.asarray(out["tilts"])]
        extra = {}
        if "wing_share" in out:
            extra["wing_share"] = round(float(np.asarray(out["wing_share"])), 3)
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
