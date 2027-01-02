"""What the start window says about each aircraft. Every figure follows from the built aircraft, and
building all of them takes longer than anybody wants to look at a start screen. So the cards are
kept on disk until the files of an aircraft, or the program, change."""

from __future__ import annotations

import contextlib
import functools
import json
import os
import threading
from collections.abc import Callable
from pathlib import Path

from . import lookup

_kept: Path | None = None  # None: only in memory
_known: dict[str, dict] | None = None  # name -> {key, card}; card None: it can't fly
_lock = threading.Lock()


def keep(file: Path | None):
    """Where they are kept."""
    global _kept, _known
    with _lock:
        _kept, _known = file, None


@functools.cache
def _program() -> str:
    """Changes with the code and data that aircraft are built from."""
    root, newest, n = Path(__file__).parents[1], 0, 0
    for folder in ("aircraft", "control", "fdm", "hangar"):
        for p in (root / folder).rglob("*"):
            if p.suffix in (".py", ".json", ".npz") and p.is_file():
                newest, n = max(newest, p.stat().st_mtime_ns), n + 1
    return f"{newest} {n}"


def all_of(describe: Callable) -> list[dict]:
    """The cards of all aircraft that can fly. ``describe(entry)`` makes one."""
    global _known
    from ..hangar import spec

    with _lock:
        if _known is None:
            _known = {}
            if _kept is not None:
                with contextlib.suppress(OSError, ValueError):
                    _known = dict(json.loads(_kept.read_text(encoding="utf-8")))
        names, changed, out = spec.names(), False, []
        for name in names:
            key = f"{_program()} {spec.folder(name)} {spec.version(name)}"
            found = _known.get(name)
            if not isinstance(found, dict) or found.get("key") != key:
                try:
                    card = describe(lookup(name))
                except (KeyError, OSError):
                    continue
                except ValueError:  # unfinished, or a damaged file
                    card = None
                _known[name] = found = {"key": key, "card": card}
                changed = True
            if found["card"] is not None:
                out.append(found["card"])
        if changed and _kept is not None:
            _known = {k: v for k, v in _known.items() if k in names}
            with contextlib.suppress(OSError):
                _kept.parent.mkdir(parents=True, exist_ok=True)
                part = _kept.with_suffix(f".{os.getpid()}")
                part.write_text(json.dumps(_known), encoding="utf-8")
                part.replace(_kept)
        return out
