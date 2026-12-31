"""Real-time live session: steps a source at a fixed frame rate, applies the control failsafe,
detects crashes, obstacle strikes and gate passages (display only), times race runs, records
flights and broadcasts StateFrames to viewers."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from collections import deque
from collections.abc import Awaitable, Callable
from pathlib import Path

from ..aircraft import entries, entry_stats, lookup, stats, suits
from ..hangar import setups
from ..sim.crash import CrashDetector
from ..sim.gates import GateDetector
from ..sim.maps import WORLDS
from ..sim.obstacles import ObstacleDetector
from ..sim.race import RaceDetector
from ..sim.surroundings import Surroundings
from ..sim.worlds import DEFAULT_WORLD
from ..viz.protocol import ControlFrame
from ..viz.recorder import Recorder, tidy
from ..viz.runs import RunStore

log = logging.getLogger("aircraftsim.live")

FAILSAFE_TIMEOUT = 0.25  # s without a control frame -> wings level (stabilized), throttle cut
HOLD_TIMEOUT = 1.0  # s without a control frame -> freeze the sim (no controller / tab hidden)
END_AFTER = 5.0  # s of simulated time from a crash or the finish to the end of the flight
RUN_PERIOD = 1 / 30  # s between the stored points of a race run


class Superseded(Exception):
    """Another aircraft was chosen while this one was being loaded."""


class LiveSession:
    def __init__(
        self,
        vehicle: str = "aerosonde",
        spawn: str | None = None,
        frame_hz: float = 60.0,
        log_dir: str | Path = "logs",
        record: bool = True,
        source_factory: Callable | None = None,
        clock: Callable[[], float] = time.monotonic,
        world: str = DEFAULT_WORLD,
    ):
        self._clock = clock
        self.frame_hz = frame_hz
        self.log_dir = Path(log_dir)
        self.recording = record
        self.endless = False  # battery: never empties (aircraft with a battery)
        self.paused = False
        self.control = ControlFrame()
        self.failsafe = True
        self.hold = True  # frozen until a controller sends input
        self.control_time = -1e9
        self._sources: dict[str, object] = {}
        self._setup: dict[str, str] = {}  # control setup chosen in the menu, else the default one
        self._factory = source_factory or self._default_factory
        self.source = None
        self.recorder: Recorder | None = None
        self.last_frame: dict | None = None
        self.detector = CrashDetector(None)
        self.gate_detector = GateDetector()
        self.obstacle_detector = ObstacleDetector()
        self.world = WORLDS[world]
        self.surroundings = Surroundings(self.world)
        self.runs = RunStore(log_dir)
        tidy(self.log_dir)
        self.race: RaceDetector | None = None
        self._run: list[tuple] = []  # (t, pos, quat) of the current race run
        self.ends: float | None = None  # when the flight ends, after a crash or the finish
        self.over = False  # it has ended: everything stands still until the next reset
        self._shown: list[dict] = []  # the displays that the viewer knows of
        self._pending: deque[dict] = deque()  # thread-safe: handle() may run in a worker
        self.vehicle_name = vehicle
        self.spawn = spawn
        self.loading: str | None = None  # the aircraft being loaded, while another one may fly
        self._choice = 0  # counts the choices of an aircraft: only the newest one counts
        self._lock = threading.Lock()
        self._greeting = threading.Lock()  # taken after _lock, never before it

    # ---------------------------------------------------------------- sources
    @staticmethod
    def _default_factory(name: str, frame_hz: float):
        if name == "jsbsim_c172p":
            from ..sources.jsbsim_source import JSBSimSource

            return JSBSimSource("c172p", frame_hz=frame_hz)
        from ..sources.fdm_source import FDMSource

        return FDMSource(lookup(name), frame_hz=frame_hz)

    @staticmethod
    def _describe(e) -> dict:
        return {
            "name": e.name,
            "title": e.title,
            "kind": e.kind,
            "hovers": e.hovers,
            "glides": e.glides,
            "spawns": list(e.spawns),
            "visual": e.visual,
            "description": e.description,
            "stats": entry_stats(e),
            "suits": suits(e),
            "type": e.extra.get("type", ""),
            "figures": list(e.extra.get("figures", ())),
        }

    def available(self) -> list[dict]:
        out = [self._describe(e) for e in entries()]
        try:
            from ..sources.jsbsim_source import JSBSIM_INFO

            text = "The C172P computed by JSBSim itself, to compare our model with."
            out.append({**JSBSIM_INFO.model_dump(), "description": text, "stats": stats("c172p")})
        except ImportError:  # pragma: no cover
            pass
        entry = getattr(self.source, "entry", None)
        if entry and all(v["name"] != entry.name for v in out):
            # deleted or changed for the worse meanwhile: it can still be flown until the next one
            text = "This aircraft was deleted or can't be built any more."
            out.append({**self._describe(entry), "description": text})
        return out

    def get_source(self, name: str, wanted: Callable[[], bool] = lambda: True):
        """The compiled aircraft. Gives up between two steps with ``Superseded`` when it is no
        longer ``wanted``."""
        cached = self._sources.get(name)
        entry = getattr(cached, "entry", None)
        if entry and (new := lookup(name)) is not entry:
            if new.extra.get("same") == entry.extra.get("same"):  # only setups or texts changed
                cached.adopt(new)
            else:
                cached.close()
                cached = None
        if cached is None:
            t0 = time.perf_counter()
            src = self._factory(name, self.frame_hz)
            for step in getattr(src, "warmup_steps", lambda: (src.warmup,))():
                if not wanted():
                    raise Superseded(name)
                step()
            log.info("compiled %s in %.1fs", name, time.perf_counter() - t0)
            self._sources[name] = src
        self._apply_battery(self._sources[name])
        self._apply_setups(name)
        return self._sources[name]

    def _apply_battery(self, src):
        if hasattr(src, "set_endless"):
            src.set_endless(self.endless)

    # ---------------------------------------------------------- control setups
    def _apply_setups(self, name: str):
        """The control setups as they are stored now (``hangar.setups``)."""
        src = self._sources.get(name)
        if not hasattr(src, "set_book"):
            return
        try:
            book = setups.of(name)
        except (KeyError, ValueError, OSError) as e:  # e.g. deleted while it is loaded
            log.warning("control setups of %s: %s", name, e)
            return
        src.set_book(book, self._setup.get(name) or book.first.id)

    def refresh_setups(self, name: str | None = None):
        """Setups or their values were changed: whatever is loaded gets them at once, without a
        new start. ``name``: one aircraft, None: all, for example after a shared design changed."""
        for n in [name] if name else list(self._sources):
            if n in self._sources:
                with self._lock:
                    self._apply_setups(n)
        self._pending.append(self.setups_now())

    def reload_code(self, name: str, ident: str):
        """Load the file of a setup again, back to the start."""
        src = self._sources.get(name)
        if ident not in getattr(src, "codes", {}):
            return
        with self._lock:
            src.reload(ident)
            if src is self.source:
                self._reset_locked()

    def code_of(self, name: str, ident: str | None = None):
        """The loaded flight code of a setup, None: of the one that flies."""
        src = self._sources.get(name)
        if ident is None:
            return getattr(src, "code", None)
        return getattr(src, "codes", {}).get(ident)

    def fly_setup(self, ident: str):
        """Change over to another control setup, also in flight."""
        with self._lock:
            book = getattr(self.source, "book", None)
            if book is None or all(s.id != ident for s in book.setups):
                return
            self._setup[self.vehicle_name] = self.source.fly_setup(ident)
            self._event(f"Control: {book.get(ident).title}", kind="setup")
        self._pending.append(self.setups_now())

    def setups_now(self) -> dict:
        """The setups the fly menu can choose from, and the one that flies."""
        book = getattr(self.source, "book", None)
        listed = [
            {"id": s.id, "title": s.title, "kind": s.kind,
             "controller": s.controller if s.kind != "diagram" else f"diagram/{s.diagram}",
             "channels": {k: r.model_dump() for k, r in s.channels.items()}, "names": s.names}
            for s in (book.setups if book else [])
        ]  # fmt: skip
        now = getattr(self.source, "setup", "")
        code = getattr(self.source, "code", None)
        shown = [{k: v for k, v in d.items() if k != "at"} for d in getattr(code, "displays", ())]
        self._shown = shown
        return {"type": "setups", "aircraft": self.vehicle_name, "setups": listed, "setup": now,
                "displays": shown,
                "board": book.get(now).board.model_dump() if book and now else {}}  # fmt: skip

    def choose(self, name: str, spawn: str | None = None):
        """Load an aircraft in the background and change over to it when it is ready. A newer
        choice replaces this one. Until then everything else works, with the aircraft before."""
        ticket = self._want(name)
        work = lambda: self._load(name, spawn, ticket)
        threading.Thread(target=work, name=f"load {name}", daemon=True).start()

    def _want(self, name: str) -> tuple[int, str | None]:
        self._choice += 1
        self.loading = name
        self._pending.append({"type": "loading", "name": name})
        return self._choice, self.spawn

    def _load(self, name: str, spawn: str | None, ticket: tuple[int, str | None]):
        number, before = ticket
        wanted = lambda: number == self._choice
        failed = {}
        try:
            src = self.get_source(name, wanted)
            if self.spawn != before:  # another map or start was chosen meanwhile
                spawn = None
            if not self._change_over(name, src, spawn, wanted):
                return
        except Superseded:
            return
        except Exception as e:  # noqa: BLE001 - e.g. an own aircraft that can't fly (yet)
            known = isinstance(e, KeyError | ValueError | OSError)
            log.warning("%s can't be loaded: %s", name, e, exc_info=not known)
            if not wanted():
                return
            failed = {"failed": name, "reason": str(e)}
            self.loading = None
        self._greet(failed)

    def select(self, name: str, spawn: str | None = None):
        """Load an aircraft and wait for it."""
        ticket = self._want(name)
        try:
            self._change_over(name, self.get_source(name), spawn, lambda: True)
        finally:
            if ticket[0] == self._choice:
                self.loading = None

    def _change_over(self, name: str, src, spawn: str | None, wanted) -> bool:
        with self._lock:
            if not wanted():
                return False
            self.loading = None
            did_not_fit = self.source is not None and "gate" not in self.spawns()
            no_floor = self.source is not None and "floor" not in self.spawns()
            self.source = src
            self.vehicle_name = name
            if did_not_fit and self.world.course:
                spawn = self.spawns()[0]  # back to the start gate, if this one fits
            elif no_floor and (spawn or self.spawn) == "gate":
                spawn = self.spawns()[0]  # from a plane to a quad: its own default
            self._reset_locked(spawn or self.spawn)
        return True

    def spawns(self) -> list[str]:
        """Where the current aircraft can start, the default first: in the start gate, if the
        world has a course and the aircraft fits through, multirotors before that on the floor
        behind it, and the aircraft's own spawns."""
        own = list(self.source.info.spawns)
        if self.world.landscape and self.world.course:
            return ["gate"]  # there is no flat ground to start from
        if not self.world.course:
            return own
        visual, gate = self.source.info.visual, self.world.gates[0]
        span = visual.get("span") or 3 * visual.get("arm", 0.0)
        if gate.width <= 1.2 * span:
            return own
        return [*(["floor"] if self.source.info.hovers else []), "gate", *own]

    def reset(self, spawn: str | None = None):
        with self._lock:
            if self.source is None:  # still loading the first aircraft
                return None
            return self._reset_locked(spawn)

    def _reset_locked(self, spawn: str | None = None):
        world = WORLDS.get(self.world.name)
        edited = world is not None and world is not self.world
        if edited:  # its file was changed: a new flight begins on the new version
            self.world, self.surroundings = world, Surroundings(world)
        spawn, offered = spawn or self.spawn, self.spawns()
        if spawn not in offered:
            spawn = offered[0]
        if spawn == "gate":
            frame = self.source.reset("gate", self.world.start)
        elif spawn == "floor":
            frame = self.source.reset("floor", self.world.floor_start)
        else:
            frame = self.source.reset(spawn)
        self._above_ground(frame)
        self.spawn = getattr(self.source, "spawn", spawn)
        self.detector = CrashDetector(getattr(self.source, "crash_limits", None))
        self.detector.reset(on_ground=bool(frame.get("contact", {}).get("on_ground", False)))
        frame["crash"] = None
        self.gate_detector = GateDetector(self.world.gates)
        self.gate_detector.reset(frame["pos"])
        self.obstacle_detector = ObstacleDetector(
            self.world.shapes() + self.world.solids(),
            getattr(self.source, "body_points", None),
            getattr(self.source, "point_names", ()),
        )
        self.obstacle_detector.reset(frame["pos"], frame["quat"])
        frame["gates"] = self.gate_detector.flag()
        self.race, self._run = None, []
        self.ends, self.over = None, False
        frame["end"] = None
        if self.world.course:
            floor, standing = self.spawn == "floor", self.spawn in ("gate", "floor")
            start = "floor" if floor else "gate"
            code = self.code_of(self.vehicle_name)
            by = code.name if code is not None else None
            best = self.runs.best(self.world.name, self.vehicle_name, start, by)
            self.race = RaceDetector(
                self.world.gates, standing, best, laps=self.world.laps, floor=floor
            )
            frame["race"] = self.race.state(frame["t"])
            self._sample_run(frame)
        self._new_recorder()
        self.last_frame = frame
        self._event(f"reset {self.vehicle_name} ({self.spawn})")
        code = getattr(self.source, "code", None)
        if [d["block"] for d in getattr(code, "displays", ())] != [d["block"] for d in self._shown]:
            self._pending.append(self.setups_now())  # its file was changed
        if edited:
            self._greet()
        return frame

    def _above_ground(self, frame: dict):
        """In a landscape the height counts from its terrain, not from the core's flat ground."""
        if (land := self.world.landscape) is not None:
            n, e, d = frame["pos"]
            frame["height_agl"] = round(-d - float(land.ground(n, e)[0]), 3)

    def _new_recorder(self, t0: float = 0.0):
        """Close the log and start the next one, if there is something to record: not after a
        crash, and on a course not before the start gate. ``t0``: when it starts."""
        self._end_recorder()
        on_course = self.race is None or self.race.t0 is not None
        if self.recording and self.detector.crash is None and on_course and not self.over:
            meta = {
                "vehicle": self.vehicle_name,
                "spawn": self.spawn,
                "info": self.source.info.model_dump(),
                "world": self.world.as_dict(),
                "t0": round(t0, 4),
            }
            self.recorder = Recorder(self.log_dir, meta)

    def _end_recorder(self, announce: bool = True):
        rec, self.recorder = self.recorder, None
        if rec is None:
            return
        rec.close()
        if rec.n_frames < 3:
            rec.path.unlink(missing_ok=True)
        elif announce:
            self._event(f"saved {rec.path.name}", log_name=rec.path.name)

    def close(self):
        self._choice += 1  # whatever is being loaded comes too late
        self.recording = False
        self._end_recorder(announce=False)
        for src in self._sources.values():
            if hasattr(src, "close"):
                src.close()

    def _event(self, msg: str, **kw):
        self._pending.append({"type": "event", "msg": msg, **kw})

    def set_world(self, name: str):
        """Switch the world and reset. Unknown names are ignored."""
        if (world := WORLDS.get(name)) is None:
            log.warning("unknown world %r", name)
            return
        with self._lock:
            self.world = world
            self.surroundings = Surroundings(self.world)
            if self.source is not None:
                # A course starts in its start gate, unless the aircraft does not fit.
                self._reset_locked(self.spawns()[0] if self.world.course else None)

    # --------------------------------------------------------------- messages
    def _greet(self, more: dict | None = None):
        """Queue a ``hello``. In one piece: the aircraft that is loaded in the background sends
        one, too, and the last one in the queue has to be the newest."""
        with self._greeting:
            self._pending.append(self.hello() | (more or {}))

    def hello(self) -> dict:
        return {
            "type": "hello",
            "vehicles": self.available(),
            "current": self.vehicle_name,
            "spawn": self.spawn,
            "info": {**self.source.info.model_dump(), "spawns": self.spawns()}
            if self.source
            else None,
            "world": self.world.as_dict(),
            "worlds": [w.as_dict() for w in WORLDS.values()],
            "recording": self.recording,
            "endless": self.endless,
            "frame_hz": self.frame_hz,
            "live": True,
            "loading": self.loading,
            **{
                k: v
                for k, v in self.setups_now().items()
                if k in ("setups", "setup", "displays", "board")
            },
        }

    def handle(self, msg: dict):
        typ = msg.get("type")
        if typ == "controls":
            self.control = ControlFrame(**{k: v for k, v in msg.items() if k != "type"})
            self.control_time = self._clock()
        elif typ == "reset":
            self.reset(msg.get("spawn"))
        elif typ == "vehicle":
            self.choose(msg["name"], msg.get("spawn"))
        elif typ == "world":
            self.set_world(msg["name"])
            self._greet()
        elif typ == "setup":
            self.fly_setup(str(msg.get("id", "")))
        elif typ == "release":  # the pilot let go (start screen, countdown): HOLD at once
            self.control_time = -1e9
        elif typ == "battery":
            self.endless = bool(msg.get("endless"))
            if self.source is not None:
                self._apply_battery(self.source)
        elif typ == "hangar":  # own aircraft were changed: new menus for everybody
            self._greet()
        elif typ == "pause":
            self.paused = bool(msg.get("value", not self.paused))
        elif typ == "record":
            with self._lock:
                self.recording = bool(msg.get("value", not self.recording))
                if self.source is not None:
                    self._new_recorder(self.last_frame["t"])

    # ------------------------------------------------------------------- loop
    def effective_control(self) -> ControlFrame:
        """Fresh controls pass through. Short dropouts (> FAILSAFE_TIMEOUT) give the RC-style
        failsafe: neutral sticks in stabilized mode (wings level) with the throttle cut.
        Long silence (> HOLD_TIMEOUT, also before the first input) freezes the sim instead,
        so nothing flies open-loop while no one is at the controls."""
        age = self._clock() - self.control_time
        self.failsafe = age > FAILSAFE_TIMEOUT
        self.hold = age > HOLD_TIMEOUT
        if not self.failsafe:
            return self.control
        c = self.control
        return ControlFrame(
            sticks=[0.0, 0.0, 0.0, 0.0],
            mode=1,
            trim=c.trim,
            aux=[0.0, 0.0, *c.aux[2:]],
            code=False,
        )

    def tick(self) -> list[dict]:
        """Advance one frame (unless paused) and return the messages to broadcast."""
        msgs = []
        while self._pending:
            msgs.append(self._pending.popleft())
        if self.last_frame is None:  # the first aircraft is still being loaded
            return msgs
        control = self.effective_control()
        if not (self.paused or self.hold or self.over):
            with self._lock:
                code = getattr(self.source, "code", None)
                failed = code is None or code.error is not None
                if not failed:  # what its channels say about the world
                    place = self.race.next if self.race is not None else 0
                    self.source.surroundings = self.surroundings.vector(
                        self.last_frame["pos"], place
                    )
                frame = self.source.step(control, 1.0 / self.frame_hz)
                self._above_ground(frame)
                if not failed and code.error is not None:
                    text = f"{code.ident.partition('/')[2]}: {code.error}"
                    self._event(f"You fly now. {text.splitlines()[0]}", kind="code")
                # Crash / touchdown detection: reported only, the simulation carries on. After a
                # successful race nothing counts any more.
                won = self.race is not None and (self.race.result or {}).get("ok")
                before = self.detector.crash
                if not won:
                    for ev in self.detector.update(frame["t"], frame.get("contact")):
                        self._event(ev["msg"], kind=ev["kind"])
                    hits = self.obstacle_detector.update(frame["t"], frame["pos"], frame["quat"])
                    for ev in self.detector.report(hits):
                        self._event(ev["msg"], kind="crash")
                frame["crash"] = self.detector.crash
                # Gate passages: a flag in the frame and events; on a course they make a race.
                passages = self.gate_detector.update(frame["t"], frame["pos"])
                frame["gates"] = self.gate_detector.flag()
                if self.race is not None:
                    self._race_step(frame, passages)
                else:
                    for ev in passages:
                        self._event(ev["msg"], **{k: ev[k] for k in ("kind", "gate", "direction")})
                frame["end"] = self._ending(frame["t"])
                self.last_frame = frame
                self._record_displays()
                if self.recorder is not None:  # with the very frame of the crash, and the last one
                    crash = self.detector.crash is not before
                    self.recorder.add(frame, force=crash or self.over)
                    if self.over:
                        self._end_recorder()
        frame = dict(self.last_frame)
        frame["type"] = "frame"
        frame["failsafe"] = self.failsafe and not self.over
        frame["paused"] = self.paused
        frame["hold"] = self.hold and not self.over
        msgs.append(frame)
        return msgs

    def _record_displays(self):
        """The displays with a curve go into the log, too, at the rate that each asks for."""
        src, code = self.source, getattr(self.source, "code", None)
        if self.recorder is None or not getattr(code, "displays", None):
            return
        plots = src.book.get(src.setup).board.plots if src.book is not None else []
        wanted = [d for d in code.displays if d["block"] in plots and d["n"]]
        found = src.signals(wanted) if wanted else None
        self.recorder.signals(wanted, *(found or ()))

    def _ending(self, t: float) -> dict | None:
        """A crash or the finish of a course ends the flight a little later."""
        if self.ends is None:
            if self.detector.crash is None and (self.race is None or self.race.result is None):
                return None
            self.ends = t + END_AFTER
        self.over = t >= self.ends - 1e-6
        return {"left": round(max(0.0, self.ends - t), 3), "over": self.over}

    def _race_step(self, frame: dict, passages: list[dict]):
        """Advance the race by one frame; store the run when it finishes successfully."""
        race = self.race
        was_running, started = race.running, race.t0 is not None
        if self.detector.crash is not None:
            race.strike(self.detector.crash["msg"])
        for ev in race.update(passages):
            self._event(**ev)
        if not started and race.t0 is not None:  # through the start gate: worth recording
            self._new_recorder(race.t0)
        if race.running or was_running:
            self._sample_run(frame, last=race.result is not None)
        frame["race"] = race.state(frame["t"])
        if was_running and race.result and race.result["ok"] and race.standing:
            info = self.source.info
            meta = {
                "world": self.world.name,
                "course": self.world.course,
                "vehicle": self.vehicle_name,
                "start": self.spawn,
                "title": info.title,
                "visual": info.visual,
                "time": race.result["time"],
                "splits": [
                    {k: s[k] for k in ("gate", "lap", "time") if k in s} for s in race.splits
                ],
            }
            code = getattr(self.source, "code", None)
            if code is not None and code.used:
                meta["code"] = code.name
            try:
                path = self.runs.save(meta, self._run)
            except OSError as e:  # a full disk must not stop the flight
                log.warning("run not saved: %s", e)
                return
            self._event("run saved", kind="run", run=f"run/{path.name}")

    def _sample_run(self, frame: dict, last: bool = False):
        t = frame["t"] - (self.race.t0 or 0.0)
        if last or not self._run or t - self._run[-1][0] >= RUN_PERIOD - 1e-6:
            self._run.append((t, frame["pos"], frame["quat"]))

    async def run(self, broadcast: Callable[[str], Awaitable[None]]):
        period = 1.0 / self.frame_hz
        next_t = time.perf_counter()
        while True:
            for m in self.tick():
                await broadcast(json.dumps(m, separators=(",", ":")))
            next_t += period
            delay = next_t - time.perf_counter()
            if delay < -0.5:  # fell far behind (e.g. compile): resync instead of bursting
                next_t = time.perf_counter()
                delay = 0.0
            await asyncio.sleep(max(0.0, delay))
