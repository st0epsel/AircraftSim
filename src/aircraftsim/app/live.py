"""Real-time live session: steps a source at a fixed frame rate, applies the
control failsafe, detects crashes and gate passages (display only), records flights and
broadcasts StateFrames to viewers."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from collections import deque
from collections.abc import Awaitable, Callable
from pathlib import Path

from ..aircraft import REGISTRY
from ..sim.crash import CrashDetector
from ..sim.gates import GateDetector
from ..viz.protocol import ControlFrame
from ..viz.recorder import Recorder

log = logging.getLogger("aircraftsim.live")

FAILSAFE_TIMEOUT = 0.25  # s without a control frame -> wings level (stabilized), throttle cut
HOLD_TIMEOUT = 1.0  # s without a control frame -> freeze the sim (no controller / tab hidden)


class LiveSession:
    def __init__(
        self,
        vehicle: str = "aerosonde",
        spawn: str = "air",
        frame_hz: float = 60.0,
        log_dir: str | Path = "logs",
        record: bool = True,
        source_factory: Callable | None = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        self._clock = clock
        self.frame_hz = frame_hz
        self.log_dir = Path(log_dir)
        self.recording = record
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

        return FDMSource(REGISTRY[name], frame_hz=frame_hz)

    def available(self) -> list[dict]:
        out = [
            {
                "name": e.name,
                "title": e.title,
                "kind": e.kind,
                "spawns": list(e.spawns),
                "visual": e.visual,
            }
            for e in REGISTRY.values()
        ]
        try:
            from ..sources.jsbsim_source import JSBSIM_INFO

            out.append(JSBSIM_INFO.model_dump())
        except ImportError:  # pragma: no cover
            pass
        return out

    def get_source(self, name: str):
        if name not in self._sources:
            src = self._factory(name, self.frame_hz)
            t0 = time.perf_counter()
            src.warmup()
            log.info("compiled %s in %.1fs", name, time.perf_counter() - t0)
            self._sources[name] = src
        return self._sources[name]

    def select(self, name: str, spawn: str | None = None):
        src = self.get_source(name)  # may compile for seconds: outside the lock
        with self._lock:
            self.source = src
            self.vehicle_name = name
            self._reset_locked(spawn or self.spawn)

    def reset(self, spawn: str | None = None):
        with self._lock:
            return self._reset_locked(spawn)

    def _reset_locked(self, spawn: str | None = None):
        spawn = spawn or self.spawn
        frame = self.source.reset(spawn)
        self.spawn = getattr(self.source, "spawn", spawn)
        self.detector = CrashDetector(getattr(self.source, "crash_limits", None))
        self.detector.reset(on_ground=bool(frame.get("contact", {}).get("on_ground", False)))
        frame["crash"] = None
        self.gate_detector = GateDetector(getattr(self.source, "gates", ()))
        self.gate_detector.reset(frame["pos"])
        frame["gates"] = self.gate_detector.flag()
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
                "gates": self.gates(),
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

    def gates(self) -> list[dict]:
        return [g.as_dict() for g in getattr(self.source, "gates", ())]

    # --------------------------------------------------------------- messages
    def hello(self) -> dict:
        return {
            "type": "hello",
            "vehicles": self.available(),
            "current": self.vehicle_name,
            "spawn": self.spawn,
            "info": self.source.info.model_dump() if self.source else None,
            "gates": self.gates() if self.source else [],
            "recording": self.recording,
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
            self.select(msg["name"], msg.get("spawn"))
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
                frame["crash"] = self.detector.crash
                # Gate passages: a flag in the frame and an event, nothing else (for now).
                for ev in self.gate_detector.update(frame["t"], frame["pos"]):
                    self._event(ev["msg"], kind="gate", gate=ev["gate"], direction=ev["direction"])
                frame["gates"] = self.gate_detector.flag()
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
