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
        self.name = ident  # for the display and the runs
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
        self.displays: list[dict] = []  # what the board in flight shows, only of a diagram
        self.busy = deque(maxlen=max(1, round(self.hz)))
        self.level, self.rates, self.names, self.params, self.notes = "", [], [], [], ""
        self.every, self.stamp = 1, None
        try:
            path, self.stamp = program.path_of(self.ident), self._stamp()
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

    def _stamp(self):
        return program.path_of(self.ident).stat().st_mtime_ns

    def outdated(self) -> bool:
        """A file has changed since it was loaded."""
        try:
            return self._stamp() != self.stamp
        except (KeyError, OSError):
            return True

    def trouble(self) -> str | None:
        """What went wrong outside of JAX in the last frame."""
        return None

    def reset(self):
        """Back to the start. A changed or broken program is loaded again."""
        try:
            stamp = self._stamp()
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


class FlightDiagram(FlightCode):
    """A block diagram that is chosen for an aircraft. For the simulation it is a controller in
    JAX; blocks outside of JAX have their own programs."""

    def __init__(self, ident: str, changed: dict[str, float], physics_hz: float, outputs):
        self.outputs, self.built, self._form = list(outputs), None, None
        super().__init__(ident, changed, physics_hz)
        self.name = f"diagram/{ident}"

    @property
    def realtime(self) -> bool:
        return self._realtime

    @realtime.setter
    def realtime(self, on: bool):
        self._realtime = on
        self._limits()

    def _limits(self):
        if self.built is not None and self.built.maker is not None:
            slow = not getattr(self, "_realtime", False)
            self.built.maker.limit[0] = program.START_LIMIT if slow else program.STEP_LIMIT

    def _stamp(self):
        """Of the diagram and of all files its blocks use."""
        from . import diagram, functions

        path = diagram.path_of(self.ident)
        out = [path.stat().st_mtime_ns]
        for b in diagram.read(self.ident)["blocks"]:
            file = str(b["set"].get("file", ""))
            try:
                if b["type"] == "own":
                    out.append(functions.path_of(file).stat().st_mtime_ns)
                elif b["type"] == "file":
                    out.append(program.path_of(file).stat().st_mtime_ns)
            except (KeyError, OSError, CodeError):
                out.append(0)
        return tuple(out)

    def load(self):
        from . import diagram

        self.kind, self.busy = "diagram", deque(maxlen=60)
        self.level, self.rates, self.params, self.notes, self.names = "", [], [], "", []
        self.every, self.debug, self.problems = 1, np.zeros(0), []
        self.on = self.used = False
        self.error, self.stamp, self.displays = None, None, []
        try:
            doc = diagram.read(self.ident)
            stamp = self._stamp()
            form = (diagram.form(doc), doc["seed"], stamp[1:])
            if form != self._form or self.built is None or self.built.diagram is None:
                self.close()
                craft = diagram.Aircraft(self.outputs, self.hz)
                self.built, self._form = diagram.build(doc, craft, self.changed), form
                self._limits()
            else:  # only numbers, places or titles: nothing to compile
                self.built.renumber(doc, self.changed)
            self.stamp = stamp
            self.problems = self.built.problems
            if self.built.diagram is None:
                p = self.problems[0]
                node = self.built.nodes.get(p["block"])
                raise CodeError(f"{node.title if node else p['block'] or 'diagram'}: {p['text']}")
            d = self.jax = self.built.diagram
            self.level, self.rates, self.names = d.level, [doc["rate"]], list(d.debug)
            self.every, self.params = divisor(d.rate, self.hz), self.built.constants()
            self.notes = "\n".join(self.built.maker.notes)
            self.displays = self.built.displays(doc)
            for p in self.params:
                self._pass_on(p["name"], p["value"])
        except (KeyError, FileNotFoundError):
            self.error = "the file is gone"
        except (CodeError, OSError) as e:
            self.error = str(e)

    def _pass_on(self, name: str, value: float):
        """A constant for a file that runs as a program of its own."""
        block, _, constant = name.partition(".")
        process = self.built.maker.processes.get(block)
        if process is not None:
            process.set(constant, value)

    def set(self, name: str, value: float):
        """A constant of this aircraft."""
        self.changed[name] = value
        if self.jax is None or not any(p["name"] == name for p in self.params):
            return
        self.built.put(name, value)
        self.jax = self.built.diagram
        try:
            self._pass_on(name, value)
        except CodeError as e:
            self.fail(str(e))

    def engage(self):
        if self.built is None or self.built.diagram is None:
            return
        for o in self.built.maker.outsides:
            o.error, o.busy = None, 0.0
        self.on = self.used = True

    def trouble(self) -> str | None:
        """Called after every frame of 1/60 s."""
        asked = self.built.maker.outsides
        self.busy.append(sum(o.busy for o in asked))
        for o in asked:
            o.busy = 0.0
        if error := next((o.error for o in asked if o.error), None):
            return error
        if self.realtime and len(self.busy) == self.busy.maxlen and self._load() > SHARE:
            return "too slow: its programs need more than half of the time"
        return None

    def _load(self) -> float:
        return float(np.mean(self.busy)) * 60.0 if self.busy else 0.0

    def close(self):
        if self.built is not None:
            self.built.close()
        self.built = self.process = self.jax = None

    def about(self) -> dict:
        return super().about() | {"id": f"diagram/{self.ident}", "problems": self.problems}

    def flag(self) -> dict:
        shown = {n.removeprefix("scope:"): float(v)
                 for n, v in zip(self.names, self.debug, strict=False)
                 if n.startswith("scope:")}  # fmt: skip
        out = super().flag() | {"id": f"diagram/{self.ident}", "debug": shown}
        if self.displays:  # None: something else flies, or no line leads to it
            out["show"] = {d["block"]: self._numbers(d) for d in self.displays}
        return out

    def _numbers(self, d: dict) -> list | None:
        x = self.debug[d["at"] : d["at"] + d["n"]]
        if not self.on or not len(x):
            return None
        return [float(f"{v:.6g}") if np.isfinite(v) else None for v in x]

    def wires(self) -> dict:
        """block -> output -> its numbers now, for the canvas."""
        out: dict = {}
        if self.built is None or self.built.diagram is None or not len(self.debug):
            return out
        at = 0
        for b, o, n in self.built.diagram.plan.wires:
            out.setdefault(b, {})[o] = [float(f"{x:.4g}") for x in self.debug[at : at + n]]
            at += n
        return out
