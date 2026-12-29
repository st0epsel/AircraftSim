"""Trajectory logs: written by live flights, RL rollouts or scripts; read by the viewer.

Two formats:

* ``.jsonl`` (one flight): first line ``{"meta": {...}}``, then one StateFrame per line.
  Appended while flying, so a crashed session still leaves a usable log.
* ``.npz`` (batches, e.g. RL evaluation): arrays ``t`` (T,), ``pos`` (E, T, 3),
  optional ``quat`` (E, T, 4), plus a JSON ``meta`` string. Use ``write_batch``.

Neither needs the server: training on a headless machine just writes files,
and ``aircraftsim view <dir>`` serves them later.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np


class Recorder:
    """Append StateFrame dicts to a .jsonl log, decimated to ``rate_hz``."""

    def __init__(
        self, log_dir: str | Path, meta: dict, rate_hz: float = 30.0, prefix: str = "flight"
    ):
        self.dir = Path(log_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        name = meta.get("vehicle", "vehicle")
        self.path = self.dir / f"{prefix}-{name}-{stamp}.jsonl"
        n = 1
        while self.path.exists():
            self.path = self.dir / f"{prefix}-{name}-{stamp}-{n}.jsonl"
            n += 1
        self.period = 1.0 / rate_hz
        self._last_t = -1e9
        self._fh = self.path.open("w")
        self._fh.write(json.dumps({"meta": {**meta, "created": stamp, "format": 1}}) + "\n")
        self.n_frames = 0

    def add(self, frame: dict, force: bool = False):
        t = frame["t"]
        if not force and t - self._last_t < self.period - 1e-9:
            return
        self._last_t = t
        self._fh.write(json.dumps(frame, separators=(",", ":")) + "\n")
        self.n_frames += 1
        if self.n_frames % 30 == 0:
            self._fh.flush()

    def close(self):
        if not self._fh.closed:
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


def list_logs(log_dir: str | Path) -> list[dict]:
    d = Path(log_dir)
    if not d.exists():
        return []
    out = []
    for p in sorted(d.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
        if p.suffix not in (".jsonl", ".npz"):
            continue
        out.append(
            {
                "name": p.name,
                "size": p.stat().st_size,
                "mtime": p.stat().st_mtime,
                "kind": p.suffix[1:],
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
    if path.suffix == ".jsonl":
        meta = {}
        t, pos, quat, extra, crash = [], [], [], {"airspeed": [], "altitude": []}, None
        with path.open() as fh:
            for i, line in enumerate(fh):
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    break  # truncated last line of an interrupted session
                if i == 0 and "meta" in rec:
                    meta = rec["meta"]
                    continue
                if crash is None and rec.get("crash"):
                    crash = {"t": rec["t"], "pos": rec["pos"], "msg": rec["crash"].get("msg", "")}
                t.append(rec["t"])
                pos.append(rec["pos"])
                quat.append(rec.get("quat", [1, 0, 0, 0]))
                extra["airspeed"].append(rec.get("airspeed", 0.0))
                extra["altitude"].append(rec.get("altitude", 0.0))
        idx = _decimate_idx(len(t), max_points)
        t0 = meta.get("t0", 0.0)  # a race log starts at the start gate
        ep = {
            "t": [round(t[i] - t0, 4) for i in idx],
            "pos": [pos[i] for i in idx],
            "quat": [quat[i] for i in idx],
            "airspeed": [extra["airspeed"][i] for i in idx],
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
