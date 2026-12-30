"""Trajectory logs: written by live flights, RL rollouts or scripts; read by the viewer.

Two formats:

* ``.jsonl.gz`` (one flight): first line ``{"meta": {...}}``, then one StateFrame per line,
  numbers with nine digits. Lines that begin with ``{"signal"`` hold what a display of a block
  diagram showed (``load_signals``). Compressed while flying and complete up to the last second,
  so a crashed session still leaves a usable log. ``.jsonl``: the same, from before 2026-12-30.
* ``.npz`` (batches, e.g. RL evaluation): arrays ``t`` (T,), ``pos`` (E, T, 3),
  optional ``quat`` (E, T, 4), plus a JSON ``meta`` string. Use ``write_batch``.

The map and the description of the aircraft are the same in many flights. Each version of them
is kept once, in ``maps/`` and ``aircraft/`` beside the logs, named by the fingerprint of its
whole content; a flight only names it. So a flight file isn't complete by itself: without these
folders its track can still be shown, but not its own map or aircraft.

Neither needs the server: training on a headless machine just writes files,
and ``aircraftsim view <dir>`` serves them later.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import time
import zlib
from pathlib import Path

import numpy as np

FLIGHT = (".jsonl", ".jsonl.gz")
KEPT = {"world": "maps", "info": "aircraft"}  # part of the meta data -> folder of its versions
EXACT = {"race", "gates", "crash", "end"}  # times that are compared with those of other files


def is_flight(path: str | Path) -> bool:
    return str(path).endswith(FLIGHT)


def _chunks(path: Path):
    """The content of a flight file, as far as it is whole."""
    with path.open("rb") as fh:
        if path.suffix != ".gz":
            yield from iter(lambda: fh.read(1 << 18), b"")
            return
        unzip = zlib.decompressobj(31)
        while raw := fh.read(1 << 16):
            try:
                yield unzip.decompress(raw)
            except zlib.error:
                return


def read_flight(path: str | Path) -> bytes:
    return b"".join(_chunks(Path(path)))


def read_meta(path: str | Path) -> dict:
    """The meta data of a flight as they are in the file. ValueError if there are none."""
    line = b""
    for part in _chunks(Path(path)):
        line += part
        if b"\n" in part:
            break
    meta = json.loads(line.split(b"\n", 1)[0])
    if not isinstance(meta, dict) or not isinstance(meta.get("meta"), dict):
        raise ValueError(f"no meta data in {path}")
    return meta["meta"]


def _keep(folder: Path, name: str, data: dict) -> str:
    """Store a version of a map or an aircraft, if it isn't there yet. Its name."""
    text = json.dumps(data, separators=(",", ":"), sort_keys=True).encode()
    version = f"{re.sub(r'[^A-Za-z0-9_-]', '_', name)}-{hashlib.sha1(text).hexdigest()[:12]}"
    path = folder / f"{version}.json.gz"
    if path.exists():
        os.utime(path)  # in use: see tidy()
        return version
    folder.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(f".{os.getpid()}.part")
    part.write_bytes(gzip.compress(text, mtime=0))
    part.replace(path)
    return version


def _full(folder: Path, meta: dict) -> dict:
    """Meta data with the versions of map and aircraft that they name."""
    meta = dict(meta)
    for key, sub in KEPT.items():
        version = (meta.get(key) or {}).get("version") if isinstance(meta.get(key), dict) else None
        if not isinstance(version, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", version):
            continue
        try:
            raw = gzip.decompress((folder / sub / f"{version}.json.gz").read_bytes())
            meta[key] = {**json.loads(raw), "version": version}
        except (OSError, EOFError, zlib.error, ValueError):
            pass  # copied without its folders: name and title are left
    return meta


def tidy(log_dir: str | Path, age: float = 3600.0) -> int:
    """Delete the versions of maps and aircraft that no flight names any more, except those used
    in the last hour (``age`` [s]): another program may just begin a flight. How many."""
    log_dir, used, n = Path(log_dir), set(), 0
    kept = [p for sub in KEPT.values() for p in (log_dir / sub).glob("*.json.gz")]
    if not kept:
        return 0
    for p in log_dir.iterdir():
        if is_flight(p):
            try:
                meta = read_meta(p)
            except (OSError, ValueError):
                return 0  # it can't be known what this one needs
            for key, sub in KEPT.items():
                if isinstance(meta.get(key), dict):
                    used.add((sub, f"{meta[key].get('version')}.json.gz"))
    for p in kept:
        ours = re.search(r"-[0-9a-f]{12}\.json\.gz$", p.name)
        try:
            if ours and (p.parent.name, p.name) not in used:
                if time.time() - p.stat().st_mtime >= age:
                    p.unlink()
                    n += 1
        except OSError:
            pass
    return n


def _short(x):
    """Numbers with nine digits: enough to get every single-precision value back exactly."""
    if isinstance(x, float):
        return float(f"{x:.9g}")
    if isinstance(x, dict):
        return {k: v if k in EXACT else _short(v) for k, v in x.items()}
    return [_short(v) for v in x] if isinstance(x, (list, tuple)) else x


class Recorder:
    """Append StateFrame dicts to the log of a flight, decimated to ``rate_hz``."""

    def __init__(
        self, log_dir: str | Path, meta: dict, rate_hz: float = 30.0, prefix: str = "flight"
    ):
        self.dir = Path(log_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        name = meta.get("vehicle", "vehicle")
        self.path = self.dir / f"{prefix}-{name}-{stamp}.jsonl.gz"
        n = 1
        while self.path.exists():
            self.path = self.dir / f"{prefix}-{name}-{stamp}-{n}.jsonl.gz"
            n += 1
        self.period = 1.0 / rate_hz
        self._last_t = -1e9
        meta = {**meta, "created": stamp, "format": 2}
        for key, sub in KEPT.items():
            if isinstance(data := meta.get(key), dict):
                title = {k: data[k] for k in ("name", "title") if k in data}
                version = _keep(self.dir / sub, str(data.get("name", name)), data)
                meta[key] = {**title, "version": version}
        self._fh = gzip.open(self.path, "wt", compresslevel=6, encoding="utf-8")
        self._line({"meta": meta})
        self._fh.flush()
        self.n_frames = 0
        self._signals: dict[str, dict] = {}  # display -> what is recorded of it now

    def add(self, frame: dict, force: bool = False):
        t = frame["t"]
        if not force and t - self._last_t < self.period - 1e-9:
            return
        self._last_t = t
        self._line(_short(frame))
        self.n_frames += 1
        if self.n_frames % 30 == 0:
            self._fh.flush()

    def signals(self, displays: list[dict], t=(), values=()):
        """The displays that are recorded now, and what they showed at the times ``t``: per
        display (len(t), values). One that isn't among them any more has been switched off."""
        now = {d["block"]: d for d in displays}
        for k in [k for k in self._signals if k not in now]:
            self._put_signal(self._signals.pop(k))
        for d, x in zip(displays, values, strict=False):
            head = {"signal": d["block"], **{k: d[k] for k in ("title", "unit", "names", "rate")},
                    "size": d["n"]}  # fmt: skip
            s = self._signals.get(d["block"])
            if s is None or s["head"] != head:
                if s is not None:
                    self._put_signal(s)
                self._line(head)
                s = self._signals[d["block"]] = {"head": head, "due": None, "t": [], "x": []}
            for at, v in zip(t, x, strict=True):
                n = int(np.floor(at * d["rate"] + 1e-3))  # which of its 1/rate intervals
                if n == s["due"]:
                    continue
                s["due"] = n
                s["t"].append(float(f"{at:.9g}"))
                s["x"].append([float(f"{y:.9g}") for y in v])
            if s["t"] and s["t"][-1] - s["t"][0] >= 0.5:
                self._put_signal(s)

    def _put_signal(self, s: dict):
        if s["t"]:
            self._line({"signal": s["head"]["signal"], "t": s["t"], "x": s["x"]})
        s["t"], s["x"] = [], []

    def _line(self, data: dict):
        self._fh.write(json.dumps(data, separators=(",", ":")) + "\n")

    def close(self):
        if not self._fh.closed:
            self.signals([])
            self._fh.close()


def write_batch(path: str | Path, t, pos, quat=None, meta: dict | None = None, **extra_arrays):
    """Write a batch of episodes (E, T, 3) to .npz for the viewer's Cube/Top views."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {"t": np.asarray(t, float), "pos": np.asarray(pos, float)}
    if quat is not None:
        arrays["quat"] = np.asarray(quat, float)
    arrays.update({k: np.asarray(v) for k, v in extra_arrays.items()})
    np.savez_compressed(path, meta=json.dumps(meta or {}), **arrays)
    return path


def load_signals(path: str | Path) -> dict[str, dict]:
    """What the displays of a block diagram showed while their curves were on, for your own
    analysis: display -> ``{title, unit, names, rate, t, x}``. ``t`` (n,) counts like the times of
    ``load_log``, ``x`` is (n, values). A display that changed its size in flight comes again as
    ``<display>#2``."""
    out, t0, now = {}, 0.0, {}
    for line in read_flight(path).splitlines():
        first = not out and line.startswith(b'{"meta"')
        if not first and not line.startswith(b'{"signal"'):
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            break
        if first:
            t0 = rec["meta"].get("t0", 0.0)
        elif "title" in rec:
            block, k = rec["signal"], 1
            key = block
            while key in out and out[key]["size"] != rec["size"]:
                k += 1
                key = f"{block}#{k}"
            now[block] = key
            old = out.get(key, {"t": [], "x": []})
            out[key] = {k: v for k, v in rec.items() if k != "signal"} | {
                "t": old["t"], "x": old["x"]}  # fmt: skip
        else:
            out[now[rec["signal"]]]["t"] += rec["t"]
            out[now[rec["signal"]]]["x"] += rec["x"]
    for s in out.values():
        s["t"] = np.array(s["t"]) - t0
        s["x"] = np.array(s["x"], float).reshape(len(s["t"]), s.pop("size"))
    return out


def list_logs(log_dir: str | Path) -> list[dict]:
    d = Path(log_dir)
    if not d.exists():
        return []
    out = []
    for p in sorted(d.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
        if not is_flight(p) and p.suffix != ".npz":
            continue
        out.append(
            {
                "name": p.name,
                "size": p.stat().st_size,
                "mtime": p.stat().st_mtime,
                "kind": "npz" if p.suffix == ".npz" else "jsonl",
            }
        )
    return out


def _decimate_idx(n: int, max_points: int) -> np.ndarray:
    if n <= max_points:
        return np.arange(n)
    return np.unique(np.linspace(0, n - 1, max_points).round().astype(int))


def load_log(path: str | Path, max_points: int = 3000) -> dict:
    """Load a log into {meta, episodes: [{t, pos, quat}]} (lists, decimated per episode)."""
    path = Path(path)
    if is_flight(path):
        meta = {}
        t, pos, quat, airspeed, crash = [], [], [], [], None
        for i, line in enumerate(read_flight(path).splitlines()):
            if not line.strip() or line.startswith(b'{"signal"'):
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                break  # truncated last line of an interrupted session
            if i == 0 and "meta" in rec:
                meta = _full(path.parent, rec["meta"])
                continue
            if crash is None and rec.get("crash"):
                crash = {"t": rec["t"], "pos": rec["pos"], "msg": rec["crash"].get("msg", "")}
            t.append(rec["t"])
            pos.append(rec["pos"])
            quat.append(rec.get("quat", [1, 0, 0, 0]))
            airspeed.append(rec.get("airspeed", 0.0))
        idx = _decimate_idx(len(t), max_points)
        t0 = meta.get("t0", 0.0)  # a race log starts at the start gate
        ep = {
            "t": [round(t[i] - t0, 4) for i in idx],
            "pos": [pos[i] for i in idx],
            "quat": [quat[i] for i in idx],
            "airspeed": [airspeed[i] for i in idx],
        }
        if crash:
            ep["crash"] = crash | {"t": round(crash["t"] - t0, 4)}
        return {"name": path.name, "meta": meta, "episodes": [ep]}
    if path.suffix == ".npz":
        z = np.load(path, allow_pickle=False)
        meta = json.loads(str(z["meta"])) if "meta" in z else {}
        t = z["t"]
        pos = z["pos"]
        if pos.ndim == 2:
            pos = pos[None]
        quat = z["quat"] if "quat" in z else None
        if quat is not None and quat.ndim == 2:
            quat = quat[None]
        idx = _decimate_idx(len(t), max_points)
        eps = []
        for e in range(pos.shape[0]):
            ep = {"t": t[idx].tolist(), "pos": pos[e][idx].tolist()}
            if quat is not None:
                ep["quat"] = quat[e][idx].tolist()
            eps.append(ep)
        return {"name": path.name, "meta": meta, "episodes": eps}
    raise ValueError(f"unsupported log format: {path}")
