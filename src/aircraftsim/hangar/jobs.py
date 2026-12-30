"""Long computations of the editor (quick estimate, wind tunnel) as processes of their own, with
low priority: flying stays smooth, and stopping one is safe at any moment."""

from __future__ import annotations

import atexit
import json
import os
import subprocess
import sys
import threading
import time

from . import spec as store

KINDS = {"estimate": "aircraftsim.hangar.estimate", "tunnel": "aircraftsim.hangar.tunnel.sweep"}


class Job:
    def __init__(self, name: str, kind: str, args: list[str] = ()):
        self.name, self.kind = name, kind
        self.state = {"kind": kind, "running": True, "progress": 0.0, "text": "Starting",
                      "error": None, "started": time.time(),
                      "mesh": "--mesh-only" in args}  # only a mesh, no flow  # fmt: skip
        self.stopped = False
        cmd = [sys.executable, "-m", KINDS[kind], name, str(store.root().resolve()), *args]
        self.proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL,
            text=True, env={**os.environ, "JAX_PLATFORMS": "cpu"},
        )  # fmt: skip
        self._err: list[str] = []
        threading.Thread(target=self._errors, daemon=True).start()
        self.thread = threading.Thread(target=self._listen, daemon=True)
        self.thread.start()

    def _errors(self):
        for line in self.proc.stderr:
            self._err = [*self._err[-19:], line.rstrip()]

    def _listen(self):
        for line in self.proc.stdout:
            try:
                msg = json.loads(line)
            except ValueError:
                continue
            if isinstance(msg, dict):
                self.state |= msg
        code = self.proc.wait()
        if code and not self.state["error"] and not self.stopped:
            last = next((x for x in reversed(self._err) if x.strip()), "")
            self.state["error"] = f"stopped unexpectedly: {last[:300]}"
        self.state |= {"running": False, "stopped": self.stopped}
        if not self.state["error"] and not self.stopped:
            self.state["progress"] = 1.0

    def stop(self, wait: float = 8.0):
        self.stopped = True
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(wait)
            except subprocess.TimeoutExpired:
                self.proc.kill()


class Jobs:
    """At most one computation per aircraft."""

    def __init__(self):
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        atexit.register(self.stop_all)

    def start(self, name: str, kind: str, args: list[str] = ()) -> dict:
        if kind not in KINDS:
            raise ValueError("unknown computation")
        store.load(name)
        with self._lock:
            old = self._jobs.get(name)
            if old and old.proc.poll() is None:
                raise ValueError("a computation is already running for this aircraft")
            self._jobs[name] = Job(name, kind, args)
        return self.state(name)

    def state(self, name: str) -> dict | None:
        job = self._jobs.get(name)
        return dict(job.state) if job else None

    def busy(self, name: str) -> bool:
        job = self._jobs.get(name)
        return bool(job and job.proc.poll() is None)

    def running(self) -> list[str]:
        return [n for n in list(self._jobs) if self.busy(n)]

    def stop(self, name: str):
        if job := self._jobs.get(name):
            job.stop()

    def stop_all(self):
        for job in list(self._jobs.values()):
            job.stop(1.0)


def polite():
    """Called by the worker itself: run behind everything else."""
    if hasattr(os, "nice"):
        os.nice(10)
