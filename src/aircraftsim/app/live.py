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

from ..aircraft import entries, entry_stats, lookup, stats
from ..hangar import controllers
from ..sim.crash import CrashDetector
from ..sim.gates import GateDetector
from ..sim.obstacles import ObstacleDetector
from ..sim.race import RaceDetector
from ..sim.worlds import DEFAULT_WORLD, WORLDS
from ..viz.protocol import ControlFrame
from ..viz.recorder import Recorder
from ..viz.runs import RunStore

log = logging.getLogger("aircraftsim.live")

FAILSAFE_TIMEOUT = 0.25  # s without a control frame -> wings level (stabilized), throttle cut
HOLD_TIMEOUT = 1.0  # s without a control frame -> freeze the sim (no controller / tab hidden)
RUN_PERIOD = 1 / 30  # s between the stored points of a race run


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
        self._factory = source_factory or self._default_factory
        self.source = None
        self.recorder: Recorder | None = None
        self.last_frame: dict | None = None
        self.detector = CrashDetector(None)
        self.gate_detector = GateDetector()
        self.obstacle_detector = ObstacleDetector()
        self.world = WORLDS[world]
        self.runs = RunStore(log_dir)
        self.race: RaceDetector | None = None
        self._run: list[tuple] = []  # (t, pos, quat) of the current race run
        self._pending: deque[dict] = deque()  # thread-safe: handle() may run in a worker
        self.vehicle_name = vehicle
        self.spawn = spawn
        self._lock = threading.Lock()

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
        quad = {}
        if e.kind == "multirotor":
            try:
                quad = {"controller": controllers.design_of(e.name).title}
            except (KeyError, ValueError, OSError):  # e.g. deleted while it is loaded
                pass
        return {
            **quad,
            "name": e.name,
            "title": e.title,
            "kind": e.kind,
            "spawns": list(e.spawns),
            "visual": e.visual,
            "description": e.description,
            "stats": entry_stats(e),
            "own": bool(e.extra.get("own")),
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
        if entry and entry.extra.get("own") and all(v["name"] != entry.name for v in out):
            # deleted or changed for the worse meanwhile: it can still be flown until the next one
            text = "This aircraft was deleted or can't be built any more."
            out.append({**self._describe(entry), "description": text})
        return out

    def get_source(self, name: str):
        cached = self._sources.get(name)
        entry = getattr(cached, "entry", None)
        if cached is None or (entry and entry.extra.get("own") and lookup(name) is not entry):
            src = self._factory(name, self.frame_hz)
            t0 = time.perf_counter()
            src.warmup()
            log.info("compiled %s in %.1fs", name, time.perf_counter() - t0)
            self._sources[name] = src
        self._apply_battery(self._sources[name])
        self._apply_controller(self._sources[name])
        return self._sources[name]

    def _apply_battery(self, src):
        if hasattr(src, "set_endless"):
            src.set_endless(self.endless)

    @staticmethod
    def _apply_controller(src):
        """A quad flies with the design chosen for it (``hangar.controllers``)."""
        entry = getattr(src, "entry", None)
        if entry is None or entry.kind != "multirotor":
            return
        try:
            src.set_controller(controllers.design_of(entry.name))
        except (KeyError, ValueError, OSError) as e:  # e.g. deleted while it is loaded
            log.warning("controller of %s: %s", entry.name, e)

    def refresh_controllers(self):
        """Designs were changed: the flying quad gets the new values at once."""
        for src in list(self._sources.values()):
            self._apply_controller(src)

    def select(self, name: str, spawn: str | None = None):
        src = self.get_source(name)  # may compile for seconds: outside the lock
        with self._lock:
            did_not_fit = self.source is not None and "gate" not in self.spawns()
            self.source = src
            self.vehicle_name = name
            if did_not_fit and self.world.course:
                spawn = self.spawns()[0]  # back to the start gate, if this one fits
            self._reset_locked(spawn or self.spawn)

    def spawns(self) -> list[str]:
        """Where the current aircraft can start: in the start gate, if the world has a course
        and the aircraft fits through, and the aircraft's own spawns."""
        own = list(self.source.info.spawns)
        if not self.world.course:
            return own
        visual, gate = self.source.info.visual, self.world.gates[0]
        span = visual.get("span") or 3 * visual.get("arm", 0.0)
        return ["gate", *own] if gate.width > 1.2 * span else own

    def reset(self, spawn: str | None = None):
        with self._lock:
            return self._reset_locked(spawn)

    def _reset_locked(self, spawn: str | None = None):
        spawn, offered = spawn or self.spawn, self.spawns()
        if spawn not in offered:
            spawn = offered[0]
        if spawn == "gate":
            frame = self.source.reset("gate", self.world.start)
        else:
            frame = self.source.reset(spawn)
        self.spawn = getattr(self.source, "spawn", spawn)
        self.detector = CrashDetector(getattr(self.source, "crash_limits", None))
        self.detector.reset(on_ground=bool(frame.get("contact", {}).get("on_ground", False)))
        frame["crash"] = None
        self.gate_detector = GateDetector(self.world.gates)
        self.gate_detector.reset(frame["pos"])
        self.obstacle_detector = ObstacleDetector(
            self.world.shapes(),
            getattr(self.source, "body_points", None),
            getattr(self.source, "point_names", ()),
        )
        self.obstacle_detector.reset(frame["pos"], frame["quat"])
        frame["gates"] = self.gate_detector.flag()
        self.race, self._run = None, []
        if self.world.course:
            best = self.runs.best(self.world.name, self.vehicle_name)
            self.race = RaceDetector(self.world.gates, standing=self.spawn == "gate", best=best)
            frame["race"] = self.race.state(frame["t"])
            self._sample_run(frame)
        self._new_recorder()
        self.last_frame = frame
        self._event(f"reset {self.vehicle_name} ({self.spawn})")
        return frame

    def _new_recorder(self):
        if self.recorder is not None:
            self.recorder.close()
            if self.recorder.n_frames < 3:
                self.recorder.path.unlink(missing_ok=True)
            else:
                self._event(f"saved {self.recorder.path.name}", log_name=self.recorder.path.name)
            self.recorder = None
        if self.recording:
            meta = {
                "vehicle": self.vehicle_name,
                "spawn": self.spawn,
                "info": self.source.info.model_dump(),
                "world": self.world.as_dict(),
            }
            self.recorder = Recorder(self.log_dir, meta)

    def close(self):
        rec, self.recording = self.recorder, False
        if rec is not None:
            rec.close()
            if rec.n_frames < 3:
                rec.path.unlink(missing_ok=True)

    def _event(self, msg: str, **kw):
        self._pending.append({"type": "event", "msg": msg, **kw})

    def set_world(self, name: str):
        """Switch the world and reset. Unknown names are ignored."""
        if name not in WORLDS:
            log.warning("unknown world %r", name)
            return
        with self._lock:
            self.world = WORLDS[name]
            if self.source is not None:
                # A course starts in its start gate, unless the aircraft does not fit.
                self._reset_locked(self.spawns()[0] if self.world.course else None)

    # --------------------------------------------------------------- messages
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
        }

    def handle(self, msg: dict):
        typ = msg.get("type")
        if typ == "controls":
            self.control = ControlFrame(**{k: v for k, v in msg.items() if k != "type"})
            self.control_time = self._clock()
        elif typ == "reset":
            self.reset(msg.get("spawn"))
        elif typ == "vehicle":
            failed = {}
            try:
                self.select(msg["name"], msg.get("spawn"))
            except (KeyError, ValueError, OSError) as e:  # an own aircraft that can't fly (yet)
                log.warning("%s can't be loaded: %s", msg["name"], e)
                failed = {"failed": msg["name"], "reason": str(e)}
            self._pending.append(self.hello() | failed)
        elif typ == "world":
            self.set_world(msg["name"])
            self._pending.append(self.hello())
        elif typ == "release":  # the pilot let go (start screen, countdown): HOLD at once
            self.control_time = -1e9
        elif typ == "battery":
            self.endless = bool(msg.get("endless"))
            if self.source is not None:
                self._apply_battery(self.source)
        elif typ == "hangar":  # own aircraft were changed: new menus for everybody
            self._pending.append(self.hello())
        elif typ == "pause":
            self.paused = bool(msg.get("value", not self.paused))
        elif typ == "record":
            with self._lock:
                self.recording = bool(msg.get("value", not self.recording))
                self._new_recorder()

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
            sticks=[0.0, 0.0, 0.0, 0.0], mode=1, trim=c.trim, aux=[0.0, 0.0, c.aux[2], 0.0]
        )

    def tick(self) -> list[dict]:
        """Advance one frame (unless paused) and return the messages to broadcast."""
        msgs = []
        while self._pending:
            msgs.append(self._pending.popleft())
        if self.source is None:
            return msgs
        control = self.effective_control()
        if not (self.paused or self.hold):
            with self._lock:
                frame = self.source.step(control, 1.0 / self.frame_hz)
                # Crash / touchdown detection: reported only, the simulation carries on.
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
                self.last_frame = frame
                if self.recorder is not None:
                    self.recorder.add(frame)
        frame = dict(self.last_frame)
        frame["type"] = "frame"
        frame["failsafe"] = self.failsafe
        frame["paused"] = self.paused
        frame["hold"] = self.hold
        msgs.append(frame)
        return msgs

    def _race_step(self, frame: dict, passages: list[dict]):
        """Advance the race by one frame; store the run when it finishes successfully."""
        race = self.race
        was_running = race.running
        if self.detector.crash is not None:
            race.strike(self.detector.crash["msg"])
        for ev in race.update(passages):
            self._event(**ev)
        if race.running or was_running:
            self._sample_run(frame, last=race.result is not None)
        frame["race"] = race.state(frame["t"])
        if was_running and race.result and race.result["ok"] and race.standing:
            info = self.source.info
            meta = {
                "world": self.world.name,
                "course": self.world.course,
                "vehicle": self.vehicle_name,
                "title": info.title,
                "visual": info.visual,
                "time": race.result["time"],
                "splits": [{k: s[k] for k in ("gate", "time")} for s in race.splits],
            }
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
