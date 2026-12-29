"""Flight code as files: which there are, what they are, compiling them, and running them beside
the simulation with a time limit. Concept: docs/concepts/signal-channels.md.

Scripts and C++ run in a process of their own, so nothing they do can stop the simulator. Both
speak the same small protocol over standard input and output, defined in ``node.py``. JAX
controllers are part of the compiled simulation step (``loop.py``)."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import select
import shutil
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path

import numpy as np

from .channels import LEVELS, N_DEBUG, N_IN, N_OUT
from .node import ERROR, HEAD, PARAM, RESET, STEP, divisor

HERE = Path(__file__).parent
EXAMPLES, CPP = HERE / "examples", HERE / "cpp"
START_LIMIT = 20.0  # s, to load a script
STEP_LIMIT = 0.25  # s, for one update; the average is limited in flying.py
CXX_FLAGS = ("-std=c++17", "-O2", "-Wall", "-Wextra", "-Wdouble-promotion", "-Wshadow")
_root = Path("controllers")


class CodeError(ValueError):
    """Something is wrong with the flight code. The text is for its author."""


def root() -> Path:
    return _root


def set_root(path: str | Path):
    global _root
    _root = Path(path)


# --------------------------------------------------------------------------------- files
def path_of(ident: str) -> Path:
    """``own/<file>`` or ``example/<file>``; nothing outside of these two folders."""
    where, _, name = ident.partition("/")
    folder = {"own": root(), "example": EXAMPLES}.get(where)
    if folder is None or not re.fullmatch(r"[A-Za-z][\w-]*\.(py|cpp)", name):
        raise KeyError(ident)
    path = (folder / name).resolve()
    if not path.is_file() or path.parent != folder.resolve():
        raise KeyError(ident)
    return path


def kind_of(path: Path) -> str:
    """``python``, ``jax`` or ``cpp``, without running the file."""
    if path.suffix == ".cpp":
        return "cpp"
    text = path.read_text(encoding="utf-8", errors="replace")
    return "jax" if re.search(r"^controller\s*(:[^=]+)?=", text, re.M) else "python"


def _summary(path: Path) -> str:
    """The first comment or docstring sentence of a file."""
    text = path.read_text(encoding="utf-8", errors="replace")[:2000]
    lines = []
    for line in text.lstrip().splitlines():
        line = line.strip()
        if path.suffix == ".cpp" and not line.startswith("//"):
            break
        line = line.strip('/"# ')
        if not line:
            break
        lines.append(line)
    return re.split(r"(?<=\.)\s", " ".join(lines), maxsplit=1)[0][:200]


def files() -> list[dict]:
    out = []
    for where, folder in (("own", root()), ("example", EXAMPLES)):
        for p in sorted(folder.glob("*")) if folder.is_dir() else ():
            try:
                path = path_of(f"{where}/{p.name}")
            except KeyError:
                continue
            about = {"id": f"{where}/{p.name}", "name": p.name, "own": where == "own"}
            out.append(about | {"kind": kind_of(path), "text": _summary(path), "path": str(path)})
    return out


def copy(ident: str) -> str:
    """Copy an example (or an own file) into the user's folder. Returns its id."""
    path = path_of(ident)
    root().mkdir(parents=True, exist_ok=True)
    target, k = root() / path.name, 2
    while target.exists():
        target, k = root() / f"{path.stem}_{k}{path.suffix}", k + 1
    shutil.copyfile(path, target)
    for extra in EXAMPLES.glob(f"{path.stem}.*") if path.parent == EXAMPLES.resolve() else ():
        if extra.suffix not in (".py", ".cpp") and not (root() / extra.name).exists():
            shutil.copyfile(extra, root() / extra.name)  # the weights of a network
    return f"own/{target.name}"


# ---------------------------------------------------------------------- choice per aircraft
def _settings_file() -> Path:
    return root() / "settings.json"


def _settings() -> dict:
    try:
        out = json.loads(_settings_file().read_text(encoding="utf-8"))
        return out if isinstance(out, dict) else {}
    except (OSError, ValueError):
        return {}


def chosen(aircraft: str) -> str | None:
    """Id of the flight code of an aircraft, None if the pilot flies."""
    ident = _settings().get(aircraft, {}).get("file")
    try:
        path_of(ident or "")
        return ident
    except KeyError:
        return None


def values(aircraft: str) -> dict[str, float]:
    """The parameters that were changed for the chosen code of an aircraft."""
    s = _settings().get(aircraft, {})
    return dict(s.get("params", {}).get(s.get("file"), {}))


def _change(aircraft: str, fn):
    table = _settings()
    fn(table.setdefault(aircraft, {}))
    root().mkdir(parents=True, exist_ok=True)
    part = _settings_file().with_suffix(".part")
    part.write_text(json.dumps(table, indent=1), encoding="utf-8")
    part.replace(_settings_file())


def choose(aircraft: str, ident: str | None):
    if ident is not None:
        path_of(ident)
    _change(aircraft, lambda s: s.update(file=ident))


def keep_value(aircraft: str, name: str, value: float | None):
    """Remember a changed parameter; None goes back to the value in the file."""

    def change(s):
        mine = s.setdefault("params", {}).setdefault(s.get("file"), {})
        mine.pop(name, None)
        if value is not None:
            mine[name] = float(value)

    _change(aircraft, change)


# ------------------------------------------------------------------------------- compile
def compile_cpp(path: Path) -> tuple[Path, str]:
    """The program for a C++ file and the compiler's warnings. Compiled again only when a file
    has changed."""
    compiler = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        raise CodeError("no C++ compiler found: install g++ (Ubuntu: sudo apt install g++)")
    sources = [path, CPP / "flight_code.h", CPP / "host.cpp"]
    beside = sorted(p for p in path.parent.glob("*.h"))
    state = [p.read_bytes() for p in (*sources, *beside)]
    key = hashlib.sha1(repr((compiler, CXX_FLAGS, state)).encode()).hexdigest()[:12]
    folder = root() / ".build"
    exe, notes = folder / f"{path.stem}-{key}", folder / f"{path.stem}-{key}.txt"
    if exe.is_file() and notes.is_file():
        return exe, notes.read_text(encoding="utf-8")
    folder.mkdir(parents=True, exist_ok=True)
    part = folder / f"{path.stem}-{key}.{os.getpid()}.part"
    args = [compiler, *CXX_FLAGS, f"-I{CPP}", str(path), str(CPP / "host.cpp"), "-o", str(part)]
    try:
        r = subprocess.run(args, capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired:
        raise CodeError("the compiler took more than two minutes") from None
    text = r.stderr.replace(f"{path.parent}/", "")
    if r.returncode:
        part.unlink(missing_ok=True)
        if "undefined reference to `flight_code::program()'" in text:
            text = "FLIGHT_CODE(YourClass, TORQUE, 400) is missing at the end of the file.\n" + text
        raise CodeError(f"it doesn't compile:\n{text[:6000]}")
    for old in folder.glob(f"{path.stem}-????????????*"):  # of earlier versions of this file
        if old != part:
            old.unlink(missing_ok=True)
    notes.write_text(text, encoding="utf-8")
    part.replace(exe)
    return exe, text


# ------------------------------------------------------------------------------- running
class Process:
    """A script or a compiled program that is asked for a command, step by step."""

    def __init__(self, path: Path, changed: dict[str, float] | None = None):
        self.path, self.kind, self.notes = Path(path), kind_of(Path(path)), ""
        if self.kind == "cpp":
            exe, self.notes = compile_cpp(self.path)
            args = [str(exe.resolve())]
        else:
            run = "import sys; from aircraftsim.control.node import main; main(sys.argv[1])"
            args = [sys.executable, "-c", run, str(self.path.resolve())]
        self._log = tempfile.TemporaryFile()
        self._p = subprocess.Popen(
            args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._log,
            cwd=self.path.resolve().parent, bufsize=0,
        )  # fmt: skip
        try:
            about = json.loads(self._answer(START_LIMIT))
            if about.get("inputs", N_IN) != N_IN:
                raise CodeError("flight_code.h doesn't fit this version of the simulator")
            self.level: str = about["level"]
            self.rates: list[float] = about["rates"]
            self.debug: list[str] = about["debug"][:N_DEBUG]
            self.params: list[dict] = about["params"]
            for name, value in (changed or {}).items():
                self.set(name, value)
        except BaseException:
            self.close()
            raise

    def stride(self, physics_hz: float) -> int:
        """Physics steps between two calls."""
        return math.gcd(*(divisor(r, physics_hz) for r in self.rates))

    def reset(self, physics_hz: float):
        self._ask(RESET, [physics_hz], START_LIMIT)

    def step(self, inputs: np.ndarray, limit: float = STEP_LIMIT) -> tuple[np.ndarray, np.ndarray]:
        """The command and the debug values for one vector of channels."""
        out = np.frombuffer(self._ask(STEP, inputs, limit), dtype="<f4")
        if out.size != N_OUT + N_DEBUG:
            raise CodeError("the answer is damaged")
        u, debug = out[:N_OUT], out[N_OUT : N_OUT + len(self.debug)]
        if not np.isfinite(u).all():
            names = LEVELS[self.level]
            i = int(np.flatnonzero(~np.isfinite(u))[0])
            what = names[i] if i < len(names) else f"value {i}"
            raise CodeError(f"/cmd/{self.level}: {what} is {u[i]}, not a number")
        return u, debug

    def set(self, name: str, value: float) -> float:
        for i, p in enumerate(self.params):
            if p["name"] == name:
                now = min(max(float(value), p["low"]), p["high"])
                self._ask(PARAM, [i, now], START_LIMIT)
                p["now"] = now
                return now
        return value  # of an earlier version of the file

    def log(self, size: int = 4000) -> str:
        """The end of what the code has printed."""
        try:
            end = os.fstat(self._log.fileno()).st_size
            return os.pread(self._log.fileno(), size, max(0, end - size)).decode(errors="replace")
        except (OSError, ValueError):
            return ""

    def close(self):
        if self._p.poll() is None:
            self._p.kill()
        self._p.wait()
        for f in (self._p.stdin, self._p.stdout, self._log):
            f.close()

    def _ask(self, kind: int, data, limit: float) -> bytes:
        body = np.asarray(data, dtype="<f4")
        try:
            self._p.stdin.write(HEAD.pack(kind, body.size) + body.tobytes())
        except (OSError, ValueError):
            raise CodeError(self._ended()) from None
        return self._answer(limit)

    def _answer(self, limit: float) -> bytes:
        until = time.perf_counter() + limit
        kind, size = HEAD.unpack(self._read(HEAD.size, until, limit))
        body = self._read(size, until, limit) if size else b""
        if kind == ERROR:
            raise CodeError(body.decode(errors="replace"))
        return body

    def _read(self, n: int, until: float, limit: float) -> bytes:
        out = b""
        while len(out) < n:
            left = until - time.perf_counter()
            if left <= 0 or not select.select([self._p.stdout], [], [], left)[0]:
                try:  # it may be busy dying
                    self._p.wait(0.3)
                    raise CodeError(self._ended())
                except subprocess.TimeoutExpired:
                    pass
                raise CodeError(f"no answer within {1000 * limit:.0f} ms")
            piece = os.read(self._p.stdout.fileno(), n - len(out))
            if not piece:
                raise CodeError(self._ended())
            out += piece
        return out

    def _ended(self) -> str:
        code = self._p.wait()
        why = {-11: "it accessed memory that isn't its own", -8: "it divided an integer by zero",
               -6: "it was aborted"}  # fmt: skip
        last = self.log(500).strip()
        text = f"the program ended: {why.get(code, f'exit code {code}')}"
        return f"{text}\n{last}" if last else text


def load_jax(path: Path):
    """The ``controller`` of a file. It is run inside the simulator."""
    from .loop import JaxController

    module = types.ModuleType(f"flight_code_{path.stem}")
    module.__file__ = str(path)
    sys.modules[module.__name__] = module  # dataclasses look there
    try:
        exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), module.__dict__)
    except Exception as e:
        from .node import _reason

        raise CodeError(_reason(str(path))) from e
    c = getattr(module, "controller", None)
    if not isinstance(c, JaxController):
        raise CodeError("`controller` must be an instance of a class derived from JaxController")
    if c.level not in LEVELS or not c.rate > 0:
        raise CodeError(f"level must be one of {', '.join(LEVELS)} and rate positive")
    return c
