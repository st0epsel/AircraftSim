"""Finished race runs and other trajectories to follow (ghosts and lines in the viewer).

A successful run is one JSON file in ``<log dir>/runs``: ``{meta, t, pos, quat}``. The meta
data carry the world, the course fingerprint, the aircraft, the time and the splits. Three
kinds of trajectories can be listed and loaded for a world:

* ``guide``          the course line flown at cruise speed (computed, ``sim/race.py``)
* ``run/<file>``     a finished run on this course, fastest first
* ``flight/<file>``  a recent recorded flight in this world, finished or not

``recordings`` lists everything that was ever flown, for the Analyze page.
"""

from __future__ import annotations

import json
import logging
import time
import zipfile
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..aircraft import AircraftEntry, lookup
from ..sim.maps import WORLDS
from ..sim.race import guide_run
from ..sim.worlds import DEFAULT_WORLD
from .recorder import is_flight, list_logs, load_log, read_flight, read_meta

log = logging.getLogger("aircraftsim.runs")
MAX_FLIGHTS = 10  # recorded flights offered per world


class RunStore:
    def __init__(self, log_dir: str | Path):
        self.log_dir = Path(log_dir)
        self.dir = self.log_dir / "runs"

    def save(self, meta: dict, samples: list[tuple]) -> Path:
        """Write a run; ``samples`` are ``(t, pos, quat)`` with t from the start of the clock."""
        self.dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        base = f"{meta['world']}-{meta['vehicle']}-{stamp}"
        path, n = self.dir / f"{base}.json", 1
        while path.exists():
            path, n = self.dir / f"{base}-{n}.json", n + 1
        t, pos, quat = zip(*samples, strict=True)
        data = {
            "meta": {**meta, "created": stamp, "format": 1},
            "t": [round(x, 4) for x in t],
            "pos": [[round(x, 3) for x in p] for p in pos],
            "quat": [[round(x, 5) for x in q] for q in quat],
        }
        part = path.with_suffix(".part")  # never leave a half-written run behind
        part.write_text(json.dumps(data, separators=(",", ":")))
        part.rename(path)
        return path

    def runs(self, world: str, vehicle: str | None = None) -> list[dict]:
        """Meta data of the runs on the world's current course, fastest first."""
        w = WORLDS.get(world)
        if w is None or not w.course or not self.dir.exists():
            return []
        out = []
        for p in self.dir.glob("*.json"):
            meta = _meta(p, p.stat().st_mtime_ns)
            if meta and meta["world"] == world and meta["course"] == w.course:
                if vehicle in (None, meta["vehicle"]):
                    start = meta.get("start", "gate")  # the only one there was at first
                    out.append({**meta, "start": start, "id": f"run/{p.name}", "kind": "run"})
        return sorted(out, key=lambda m: m["time"])

    def best(
        self, world: str, vehicle: str, start: str = "gate", code: str | None = None
    ) -> dict | None:
        """The best run from a start position (``gate`` or ``floor``), flown by the pilot or by
        the flight code ``code``."""
        fits = lambda r: r["start"] == start and r.get("code") == code
        return next((r for r in self.runs(world, vehicle) if fits(r)), None)

    def flights(self, world: str) -> list[dict]:
        """The most recent recorded flights in a world (``logs/*.jsonl.gz``)."""
        if not self.log_dir.exists():
            return []
        out = []
        files = [p for p in self.log_dir.iterdir() if is_flight(p)]
        files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        for p in files[:200]:
            meta = _log_meta(p)
            if (meta.get("world") or {}).get("name") == world:
                info = meta.get("info") or {}
                out.append(
                    {
                        "id": f"flight/{p.name}",
                        "kind": "flight",
                        "vehicle": meta.get("vehicle", ""),
                        "title": info.get("title", ""),
                        "spawn": meta.get("spawn", ""),
                        "created": meta.get("created", ""),
                    }
                )
            if len(out) == MAX_FLIGHTS:
                break
        return out

    def recordings(self) -> list[dict]:
        """All logs, newest first, with what is needed to group and label them: world, aircraft,
        duration and how the flight ended. A finished run whose flight was not recorded is
        listed, too (name ``run/<file>``)."""
        out = []
        for e in list_logs(self.log_dir):
            path, mtime = self.log_dir / e["name"], int(e["mtime"] * 1e9)
            if e["kind"] == "npz":
                meta, end = _batch_meta(path, mtime), {}
            else:
                meta, end = _log_meta(path), dict(_log_end(path, mtime))
                if not end:  # nothing was flown
                    continue
                end["duration"] -= meta.get("t0", 0.0)
            out.append({**e, **_labels(meta), **end})
        flown = {(e["world"], e["vehicle"], e["time"]) for e in out if e.get("time")}
        for p in self.dir.glob("*.json") if self.dir.exists() else ():
            st = p.stat()
            meta = _meta(p, st.st_mtime_ns)
            if meta and (meta["world"], meta["vehicle"], meta["time"]) not in flown:
                out.append({"name": f"run/{p.name}", "size": st.st_size, "mtime": st.st_mtime,
                            "kind": "run", **_labels(meta), "duration": meta["time"],
                            "result": "finished", "time": meta["time"]})  # fmt: skip
        return sorted(out, key=lambda e: e["mtime"], reverse=True)

    def recording(self, name: str, max_points: int = 3000) -> dict | None:
        """One of them as ``{name, meta, episodes: [{t, pos, quat}]}``."""
        if name.startswith("run/"):
            data = self.load(name, "", "")
            if data is None:
                return None
            ep = {k: data.pop(k) for k in ("t", "pos", "quat")}
            meta = {**data, "info": {"title": data["title"], "visual": data.get("visual") or {}}}
            return {"name": name, "meta": meta, "episodes": [ep]}
        path = (self.log_dir / name).resolve()
        if path.parent != self.log_dir.resolve() or not path.is_file():
            return None
        return load_log(path, max_points) if is_flight(path) or path.suffix == ".npz" else None

    def trajectories(self, world: str, vehicle: str, start: str = "gate") -> list[dict]:
        """Everything that can be shown in a world, the guide for ``vehicle`` first."""
        out = []
        if (w := WORLDS.get(world)) and w.course and (e := _entry(vehicle)):
            g = _guide(world, e, start)
            out.append({"id": "guide", "kind": "guide", "vehicle": vehicle, "title": e.title,
                        "time": g["time"], "created": ""})  # fmt: skip
        return out + self.runs(world) + self.flights(world)

    def load(self, ident: str, world: str, vehicle: str, start: str = "gate") -> dict | None:
        """One trajectory as ``{id, vehicle, title, visual, time, splits, t, pos, quat}``."""
        if ident == "guide":
            w, e = WORLDS.get(world), _entry(vehicle)
            if w is None or not w.course or e is None:
                return None
            return {"id": ident, "vehicle": vehicle, "title": e.title, "visual": e.visual,
                    **_guide(world, e, start)}  # fmt: skip
        kind, _, name = ident.partition("/")
        folder = {"run": self.dir, "flight": self.log_dir}.get(kind)
        if folder is None:
            return None
        path = (folder / name).resolve()
        if path.parent != folder.resolve() or not path.is_file():
            return None
        if kind == "flight":
            if not is_flight(path):
                return None
            data = load_log(path, max_points=6000)
            meta, ep = data["meta"], data["episodes"][0]
            info = meta.get("info") or {}
            return {"id": ident, "vehicle": meta.get("vehicle", ""), "title": info.get("title", ""),
                    "visual": info.get("visual") or {}, "time": None, "splits": [],
                    "t": ep["t"], "pos": ep["pos"], "quat": ep["quat"]}  # fmt: skip
        try:
            data = json.loads(path.read_text())
            return {"id": ident, **data["meta"], **{k: data[k] for k in ("t", "pos", "quat")}}
        except (json.JSONDecodeError, KeyError):
            return None


def _entry(vehicle: str):
    """Registry entry; the JSBSim reference uses that of our own C172P."""
    try:
        return lookup(vehicle)
    except (KeyError, ValueError, OSError):  # deleted, or an own aircraft that is unfinished
        return lookup("c172p") if "c172p" in vehicle else None


@lru_cache(maxsize=64)
def _guide(world: str, e: AircraftEntry, start: str) -> dict:
    w = WORLDS[world]
    floor = w.floor_start[0] if start == "floor" else None
    return guide_run(w.gates, e.kind, e.cruise_speed, laps=w.laps, floor=floor)


@lru_cache(maxsize=2048)
def _meta(path: Path, _mtime: int) -> dict | None:
    try:
        meta = json.loads(path.read_text())["meta"]
        if all(k in meta for k in ("world", "course", "vehicle", "time", "splits")):
            return meta
    except (OSError, json.JSONDecodeError, KeyError, TypeError):
        pass
    log.warning("ignoring unreadable run %s", path.name)
    return None


def _labels(meta: dict) -> dict:
    """World and aircraft of a log. Logs from before there were worlds were flown over what is
    the flat field today."""
    world = meta.get("world") or DEFAULT_WORLD
    name = world.get("name", DEFAULT_WORLD) if isinstance(world, dict) else str(world)
    known = WORLDS.get(name)
    title = known.title if known else world.get("title", name) if isinstance(world, dict) else name
    vehicle = str(meta.get("vehicle") or "unknown")
    aircraft = (meta.get("info") or {}).get("title") or meta.get("title") or vehicle
    return {"world": name, "world_title": title, "vehicle": vehicle, "title": aircraft,
            "created": meta.get("created", "")}  # fmt: skip


@lru_cache(maxsize=2048)
def _batch_meta(path: Path, _mtime: int) -> dict:
    try:
        with np.load(path, allow_pickle=False) as z:
            return json.loads(str(z["meta"])) if "meta" in z else {}
    except (OSError, ValueError, zipfile.BadZipFile):
        return {}


@lru_cache(maxsize=2048)
def _log_end(path: Path, _mtime: int) -> dict:
    """Duration and outcome of a flight log, from its last complete frame. {} = no frames."""
    lines, reach = [], 65536
    try:
        data = read_flight(path)
        while not lines:  # further back, as long as there are only the lines of displays
            found = data[-reach:].splitlines()[0 if reach >= len(data) else 1 :]
            lines = [x for x in found if not x.startswith((b'{"signal"', b'{"meta"'))]
            if reach >= len(data):
                break
            reach *= 8
    except OSError:
        return {}
    for line in reversed(lines[-3:]):
        try:
            f = json.loads(line)
        except ValueError:  # cut off while writing
            continue
        if not isinstance(f, dict) or "t" not in f:
            continue
        run = (f.get("race") or {}).get("result")
        result = ("finished" if run["ok"] else "failed") if run else ""
        if f.get("crash") and result != "finished":
            result = "crashed"
        time = run["time"] if run and run["ok"] else None
        crash = str((f.get("crash") or {}).get("msg", "")).removeprefix("CRASH: ")
        return {"duration": f["t"], "result": result, "time": time, "crash": crash}
    return {}


def _log_meta(path: Path) -> dict:
    try:
        return read_meta(path)
    except (OSError, ValueError):
        return {}
