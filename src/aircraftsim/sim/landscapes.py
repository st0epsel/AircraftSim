"""Finished landscapes in ``maps/landscapes/<name>/`` (game layer). They are made elsewhere, for
example by swissloader; here they are only read. The format is
described in swissloader, docs/format.md."""

from __future__ import annotations

import json
from pathlib import Path

from . import maps

FORMAT = 5  # the same number is in viz/static/js/landscape/index.js


def folder(name: str) -> Path:
    if not maps.NAME.fullmatch(name):
        raise KeyError(name)
    return maps.root() / "landscapes" / name


def about(name: str) -> dict:
    """What ``landscape.json`` says: place, size, whether it is only a preview."""
    if text := problem(name):
        raise ValueError(text)
    return json.loads((folder(name) / "landscape.json").read_text(encoding="utf-8"))


def problem(name: str) -> str | None:
    """Why a landscape can't be used, None if it can."""
    try:
        text = (folder(name) / "landscape.json").read_text(encoding="utf-8")
        found = json.loads(text)["format"]
    except (KeyError, FileNotFoundError, NotADirectoryError):
        return f"there is no landscape “{name}” in {maps.root() / 'landscapes'}"
    except (OSError, ValueError, TypeError) as e:
        return f"the landscape “{name}” can't be read: {e}"
    if found != FORMAT:
        return f"the landscape “{name}” has the format {found}, needed is {FORMAT}: make it again"
    return None
