"""Swiss landscapes for the map maker: asks swissloader, a separate program, for a preview of a
place and for the finished landscape. It runs as a process of its own, because a build takes
minutes and up to 5 GB of memory; stopping the process cancels it, and what was there before
stays. Concept: docs/concepts/maps.md."""

from __future__ import annotations

import atexit
import contextlib
import importlib.util
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

from ..sim import landscapes
from ..sim.maps import WORLDS

log = logging.getLogger(__name__)
HOME = Path(__file__).parents[3]  # of this repository, if it runs from there
MISSING = (
    "Swiss landscapes need the program swissloader. Put its folder next to that of AircraftSim, "
    "or name it in the environment variable SWISSLOADER"
)
WAIT = 600  # [s] for a preview


def loader() -> tuple[list[str], dict[str, str]]:
    """The command that starts swissloader, and its environment. ValueError if it isn't there."""
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    named = os.environ.get("SWISSLOADER")
    if not named and importlib.util.find_spec("maploader"):  # installed with this program
        return [sys.executable, "-m", "maploader.cli", "job"], env
    home = Path(named) if named else HOME.with_name("swissloader")
    if not (home / "src" / "maploader" / "library.py").is_file():
        raise ValueError(MISSING + (f"; {home} isn't it" if named else ""))
    own = [home / ".venv" / "bin" / "python", home / ".venv" / "Scripts" / "python.exe"]
    python = next((p for p in own if p.is_file()), None)
    if python is None:
        raise ValueError(f"{home} isn't set up yet: run “uv sync” there once")
    env["PYTHONPATH"] = str(home / "src")
    return [str(python), "-m", "maploader.cli", "job"], env


def missing() -> str | None:
    """Why there can't be Swiss landscapes, None if there can."""
    try:
        loader()
    except ValueError as e:
        return str(e)
    return None


def place(text: str) -> tuple[float, float]:
    """East and north in Swiss coordinates (LV95) from "2669650, 1204270", or from latitude and
    longitude as maps on the internet give them. Formulas of swisstopo, good to about a metre."""
    try:
        a, b = (
            float(v.replace("'", "").replace("’", "")) for v in text.replace(";", ",").split(",")
        )
    except ValueError:
        raise ValueError(
            "the place needs two numbers with a comma between them, for example "
            "2686000, 1157000 or 46.5606, 8.5617"
        ) from None
    if abs(a) <= 90 and abs(b) <= 180:
        p, q = (a * 3600 - 169028.66) / 1e4, (b * 3600 - 26782.5) / 1e4
        east = 2600072.37 + 211455.93 * q - 10938.51 * q * p - 0.36 * q * p**2 - 44.54 * q**3
        north = (1200147.07 + 308807.95 * p + 3745.25 * q**2 + 76.63 * p**2
                 - 194.56 * q**2 * p + 119.79 * p**3)  # fmt: skip
        return round(east), round(north)
    if a < 1e6:  # the older ones, without the millions in front
        a, b = a + 2e6, b + 1e6
    return (a, b) if a > b else (b, a)


class Job:
    """One request to swissloader."""

    def __init__(self, ask: dict, then=lambda: None):
        self.share, self.text, self.error, self.running = 0.0, "", None, True
        self.cancelled = False
        self.folder = Path(ask["folder"])
        cmd, env = loader()
        self._said = tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace")
        self._run = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._said,
            env=env, text=True, encoding="utf-8",
        )  # fmt: skip
        self._then = then
        self._thread = threading.Thread(target=self._follow, args=(ask,), daemon=True)
        self._thread.start()

    def _follow(self, ask: dict):
        done = None
        try:
            with contextlib.suppress(BrokenPipeError):
                self._run.stdin.write(json.dumps(ask) + "\n")
                self._run.stdin.close()
            for line in self._run.stdout:
                try:
                    said = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(said, dict):
                    continue
                self.share = said.get("share", self.share)
                self.text = said.get("text") or self.text
                self.error = said.get("error", self.error)
                done = said if said.get("done") else done
            self._run.wait()
            if done is None and self.error is None:
                self._said.seek(0)
                last = self._said.read().strip().splitlines()[-1:]
                self.error = f"swissloader stopped: {(last or ['without a word'])[0][:300]}"
            elif done and done.get("format") != landscapes.FORMAT:
                self.error = (
                    f"swissloader makes the format {done.get('format')}, needed is "
                    f"{landscapes.FORMAT}: the two programs have to be of the same version"
                )
            if self.error is None and not self.cancelled:
                self._then()
        except Exception as e:
            log.exception("the work for %s failed", self.folder)
            self.error = str(e) or type(e).__name__
        finally:
            self._said.close()
            self._clear()
            self.running = False

    def _clear(self):
        """What a stopped process leaves beside the folder."""
        part, old = (self.folder.with_name(f".{self.folder.name}.{k}") for k in ("part", "old"))
        if old.is_dir() and not self.folder.exists():  # stopped while it was replaced
            old.rename(self.folder)
        for p in (part, old):
            shutil.rmtree(p, ignore_errors=True)

    def wait(self, seconds: float):
        self._thread.join(seconds)
        if self.running:
            self.cancel()
            raise ValueError("this takes too long: is the internet slow, or gone?")

    def cancel(self):
        self.cancelled = True
        if self._run.poll() is None:
            self._run.terminate()
            try:
                self._run.wait(5)
            except subprocess.TimeoutExpired:
                self._run.kill()
        self._thread.join(10)

    def as_dict(self) -> dict:
        out = {"running": self.running, "share": self.share, "text": self.text}
        return out | {"error": None if self.cancelled else self.error, "cancelled": self.cancelled}


class Builder:
    """Makes maps with a preview, and their landscapes, one at a time for each map."""

    def __init__(self):
        self.jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        atexit.register(self.stop)

    def running(self) -> list[str]:
        return [f"the map {n}" for n, job in list(self.jobs.items()) if job.running]

    def stop(self):
        for job in list(self.jobs.values()):
            if job.running:
                job.cancel()

    def create(self, title: str, where: str, size: float) -> str:
        """A new map with the preview of a place. Waits for it: a few seconds."""
        east, north = place(where)
        name = WORLDS.free(title)
        folder = landscapes.folder(name)
        ask = {"do": "preview", "folder": str(folder), "east": east, "north": north}
        job = Job(ask | {"size": int(size)})
        job.wait(WAIT)
        if job.error:
            raise ValueError(job.error)
        return WORLDS.create(title, landscape=name)

    def build(self, name: str) -> Job:
        """Starts the build of a map's landscape along its course, as it is now."""
        with self._lock:
            old = self.jobs.get(name)
            if old and old.running:
                raise ValueError("this map is being built already")
            state = WORLDS.state(name)
            if state.valid is None or state.problems:
                raise ValueError("the file has errors: correct them first")
            have = state.valid.world.landscape
            if not have:
                raise ValueError("this map has no Swiss landscape")
            at = landscapes.about(have)
            m = json.loads(state.text)
            # A landscape that other maps use, too, stays as it is.
            mine = have if WORLDS.users(have) == [name] else WORLDS.free(name)
            gates = [{k: g[k] for k in ("at", "heading", "tilt") if k in g}
                     for g in m.get("gates", [])]  # fmt: skip
            ask = {
                "do": "build", "folder": str(landscapes.folder(mine)), "east": at["place"]["east"],
                "north": at["place"]["north"], "size": int(at["size"]), "gates": gates or None,
                "closed": bool(m.get("laps")), "title": m["title"],
            }  # fmt: skip

            def then():
                if text := landscapes.problem(mine):
                    raise ValueError(text)
                if mine != have:
                    WORLDS.change(name, {"landscape": mine})

            self.jobs[name] = Job(ask, then)
            return self.jobs[name]

    def cancel(self, name: str):
        if (job := self.jobs.get(name)) and job.running:
            job.cancel()

    def state(self, name: str) -> dict | None:
        job = self.jobs.get(name)
        return job.as_dict() if job else None
