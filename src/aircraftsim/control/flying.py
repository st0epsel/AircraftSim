"""Flight code that is chosen for an aircraft: loading it, switching it on and off, and what the
viewer shows about it. ``sources/fdm_source.py`` asks it for commands."""

from __future__ import annotations

import logging
import time
from collections import deque

import numpy as np

from . import program
from .node import divisor
from .program import CodeError

log = logging.getLogger("aircraftsim.control")
SHARE = 0.5  # of the time that may be spent in the code, over a second of flight


class FlightCode:
    def __init__(self, ident: str, changed: dict[str, float], physics_hz: float):
        self.ident, self.changed, self.hz = ident, dict(changed), physics_hz
        self.process = self.jax = None
        self.realtime = True  # False: no time limits
        self.load()

    def load(self):
        """(Again) from the file. Errors are kept in ``error``."""
        self.close()
        self.error: str | None = None
        self.on = False  # it flies
        self.used = False  # it has flown since the last reset
        self.debug = np.zeros(0)
        self.busy = deque(maxlen=max(1, round(self.hz)))
        self.level, self.rates, self.names, self.params, self.notes = "", [], [], [], ""
        self.every, self.stamp = 1, None
        try:
            path = program.path_of(self.ident)
            self.stamp = path.stat().st_mtime_ns
            self.kind = program.kind_of(path)
            if self.kind == "jax":
                c = self.jax = program.load_jax(path)
                self.level, self.rates, self.names = c.level, [c.rate], list(c.debug)
                self.every = divisor(c.rate, self.hz)
            else:
                p = self.process = program.Process(path, self.changed)
                self.level, self.rates, self.names = p.level, p.rates, p.debug
                self.params, self.notes = p.params, p.notes
                self.every = p.stride(self.hz)
        except KeyError:
            self.error = "the file is gone"
        except (CodeError, OSError) as e:
            self.error = str(e)

    def reset(self):
        """Back to the start. A changed or broken program is loaded again."""
        try:
            stamp = program.path_of(self.ident).stat().st_mtime_ns
        except (KeyError, OSError):
            stamp = None
        if stamp != self.stamp or self.error is not None:
            self.load()
        self.on = self.used = False
        self.busy.clear()

    def engage(self):
        try:
            if self.process is not None:
                self.process.reset(self.hz)
            self.on = self.used = True
        except CodeError as e:
            self.fail(str(e))

    def ask(self, inputs: np.ndarray) -> np.ndarray:
        """The command of a script or program. ``CodeError`` if there is none."""
        t0 = time.perf_counter()
        limit = program.STEP_LIMIT if self.realtime else program.START_LIMIT
        u, self.debug = self.process.step(inputs, limit)
        self.busy.append(time.perf_counter() - t0)
        calls = self.hz / self.every  # per second
        if self.realtime and len(self.busy) >= calls and self._load() > SHARE:
            raise CodeError(
                f"too slow: {1e3 * np.mean(self.busy):.1f} ms per update, "
                f"{calls:.0f} times per second"
            )
        return u

    def _load(self) -> float:
        """Share of real time that is spent in the code."""
        return float(np.mean(self.busy)) * self.hz / self.every if self.busy else 0.0

    def fail(self, reason: str):
        log.warning("%s: %s", self.ident, reason)
        self.error, self.on = reason, False

    def set(self, name: str, value: float):
        self.changed[name] = value
        if self.process is not None and self.error is None:
            try:
                self.process.set(name, value)
            except CodeError as e:
                self.fail(str(e))

    def close(self):
        if self.process is not None:
            self.process.close()
        self.process = self.jax = None

    def about(self) -> dict:
        """Everything the page about it shows."""
        return {
            "id": self.ident, "kind": getattr(self, "kind", ""), "level": self.level,
            "rates": [self.hz / divisor(r, self.hz) for r in self.rates], "wanted": self.rates,
            "params": self.params, "notes": self.notes, "error": self.error,
            "log": self.process.log() if self.process is not None else "",
        }  # fmt: skip

    def flag(self) -> dict:
        """Per frame."""
        return {
            "id": self.ident,
            "state": "failed" if self.error is not None else "on" if self.on else "off",
            "msg": self.error,
            "load": round(self._load(), 3),
            "debug": {n: float(v) for n, v in zip(self.names, self.debug, strict=False)},
        }
