"""Functions of the user as blocks of a diagram: the files in ``controllers/blocks``, what their
functions want, whether JAX can follow them, and running them. Concept:
docs/concepts/block-diagrams.md, section 6.

A Python file is first looked at in a process of its own (``main``), so that nothing it does can
stop the simulator. A function that JAX can follow is then loaded into the simulator, the others
stay outside, like C++. No JAX is imported here before it is needed."""

from __future__ import annotations

import copy
import inspect
import json
import re
import shutil
import sys
import types
from pathlib import Path

import numpy as np

from .node import ERROR, HEAD, OK, RESET, STEP, _reason
from .program import EXAMPLES, START_LIMIT, STEP_LIMIT, CodeError, Program, compile_block, root

TRY = 4
LIMIT = 1e6
TEMPLATES = {"jax": "filter_jax.py", "python": "filter_python.py", "cpp": "filter_cpp.cpp"}


def folder() -> Path:
    return root() / "blocks"


def path_of(name: str) -> Path:
    path = folder() / name
    if not re.fullmatch(r"[A-Za-z]\w*\.(py|cpp)", name) or not path.is_file():
        raise CodeError(f"there is no file {name} in {folder()}")
    return path


# ------------------------------------------------------------------------ what they want
def _python(module) -> dict[str, dict]:
    """name -> what the function wants."""
    out = {}
    for name, fn in vars(module).items():
        inner = inspect.unwrap(fn) if callable(fn) else None
        if name.startswith("_") or not inspect.isfunction(inner):
            continue
        if inner.__module__ == module.__name__:
            out[name] = _signature(name, fn, inner)
    return out


def _signature(name, fn, inner) -> dict:
    try:
        args = inspect.signature(inner, eval_str=True).parameters.values()
    except Exception:  # noqa: BLE001 - annotations that can't be computed
        args = inspect.signature(inner).parameters.values()
    about = {"name": name, "text": (inspect.getdoc(fn) or "").split("\n\n")[0].replace("\n", " "),
             "ins": [], "constants": [], "dt": False, "memory": False, "outs": None}  # fmt: skip
    for p in args:
        note = None if p.annotation is p.empty else p.annotation
        if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD, p.POSITIONAL_ONLY):
            raise ValueError(f"{name}: every argument needs a name, so no * and no /")
        if p.name == "dt":
            about["dt"] = True
        elif p.name == "memory":
            if p.default is p.empty:
                raise ValueError(f"{name}: memory needs its start value: memory=0.0")
            about["memory"] = True
        elif p.default is p.empty:
            size = note if isinstance(note, int) and not isinstance(note, bool) else 0
            about["ins"].append([p.name, size])
        elif isinstance(p.default, int | float):
            low, high = -LIMIT, LIMIT
            if isinstance(note, tuple) and len(note) == 2:
                low, high = map(float, note)
            about["constants"].append(
                {"name": p.name, "value": float(p.default), "low": low, "high": high}
            )
        else:
            raise ValueError(f"{name}: the default of {p.name} has to be a number")
    return about


_CPP = re.compile(r"^[ \t]*(void|float)\s+(\w+)\s*\(([^()]*)\)\s*\{", re.M)
_NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"


def _cpp(text: str) -> dict[str, dict]:
    """The same for C++, from the text."""
    lines = re.sub(r"//[^\n]*|/\*.*?\*/", lambda m: re.sub(r"[^\n]", " ", m[0]), text, flags=re.S)
    out = {}
    for m in _CPP.finditer(lines):
        before = lines[: m.start()]
        if before.count("{") != before.count("}"):
            continue  # a member of a class
        kind, name, args = m.groups()
        about = {"name": name, "text": _above(text, m.start()), "ins": [], "constants": [],
                 "dt": False, "memory": False, "outs": [], "call": []}  # fmt: skip
        if kind == "float":
            about["outs"].append(["out", 1])
        for arg in filter(None, (" ".join(a.split()) for a in args.split(","))):
            _argument(name, arg, about)
        if not about["outs"]:
            raise ValueError(f"{name} has no output: return a float, or take float out[3]")
        out[name] = about
    return out


def _argument(fn: str, arg: str, about: dict):
    if arg == "float dt":
        about["dt"] = True
        about["call"].append(["dt"])
    elif m := re.fullmatch(r"([A-Za-z_]\w*) ?& ?memory", arg):
        about["memory"] = m[1]
        about["call"].append(["memory"])
    elif m := re.fullmatch(rf"(?:const )?float (\w+) ?= ?({_NUM})f?", arg):
        about["constants"].append(
            {"name": m[1], "value": float(m[2]), "low": -LIMIT, "high": LIMIT}
        )
        about["call"].append(["constant"])
    elif m := re.fullmatch(r"(const )?float (\w+) ?\[ ?(\d+) ?\]", arg):
        about["ins" if m[1] else "outs"].append([m[2], int(m[3])])
        about["call"].append(["in" if m[1] else "out", int(m[3]), True])
    elif m := re.fullmatch(r"float ?& ?(\w+)", arg):
        about["outs"].append([m[1], 1])
        about["call"].append(["out", 1, False])
    elif m := re.fullmatch(r"(?:const )?float (\w+)", arg):
        about["ins"].append([m[1], 1])
        about["call"].append(["in", 1, False])
    else:
        raise ValueError(
            f"{fn}: can't read the argument “{arg}”. Possible: float x, const float x[3], "
            "float gain = 1.0f, float dt, Struct &memory, float out[3], float &out"
        )


def _above(text: str, at: int) -> str:
    """The comment right above a function."""
    lines = []
    for line in reversed(text[:at].rstrip("\n").split("\n")):
        if not line.strip().startswith("//"):
            break
        lines.append(line.strip().lstrip("/ "))
    return " ".join(reversed(lines))


def _wrapper(path: Path, about: dict) -> str:
    """A program that asks one C++ function, over the protocol of ``node.py``."""
    n_const = len(about["constants"])
    at_const, at_in, at_out, args = 2, 2 + n_const, 0, []
    if about["outs"][0][0] == "out" and sum(c[0] == "out" for c in about["call"]) < len(
        about["outs"]
    ):
        at_out = 1  # what it returns
    returns = at_out == 1
    for kind, *more in about["call"]:
        if kind == "dt":
            args.append("d[1]")
        elif kind == "memory":
            args.append("memory")
        elif kind == "constant":
            args.append(f"d[{at_const}]")
            at_const += 1
        elif kind == "in":
            args.append(f"&d[{at_in}]" if more[1] else f"d[{at_in}]")
            at_in += more[0]
        else:
            args.append(f"&o[{at_out}]" if more[1] else f"o[{at_out}]")
            at_out += more[0]
    memory = about["memory"]
    call = f"{'o[0] = ' if returns else ''}{about['name']}({', '.join(args)});"
    return f"""// Made by AircraftSim around {path.name}. Messages as in control/node.py.
#include {json.dumps(str(path.resolve()))}
#include <stdint.h>
#include <stdio.h>
#include <unistd.h>

int main() {{
    FILE *to = fdopen(dup(1), "wb");
    dup2(2, 1);
    setvbuf(stdout, nullptr, _IOLBF, 0);
    static float d[{at_in + 1}], o[{at_out}];
    {f"static {memory} memory;" if memory else ""}
    int32_t head[2];
    while (fread(head, 4, 2, stdin) == 2) {{
        if (head[1] != {at_in} || fread(d, 4, {at_in}, stdin) != {at_in}) {{ return 2; }}
        {f"if (d[0] < 0.5f) {{ memory = {memory}{{}}; }}" if memory else ""}
        {call}
        const int32_t answer[2] = {{0, {4 * at_out}}};
        fwrite(answer, 4, 2, to);
        fwrite(o, 4, {at_out}, to);
        fflush(to);
    }}
    return 0;
}}
"""


# --------------------------------------------------------------------------- calling them
def arguments(about: dict, xs: list, constants: list, memory, dt) -> dict:
    """What a Python function is called with. A signal of size 1 is a plain number."""
    out = {n: x[0] if len(x) == 1 else x for (n, _), x in zip(about["ins"], xs, strict=True)}
    out |= {c["name"]: v for c, v in zip(about["constants"], constants, strict=True)}
    if about["dt"]:
        out["dt"] = dt
    if about["memory"]:
        out["memory"] = memory
    return out


def results(about: dict, answer) -> tuple[list, object]:
    """[(name, value)], memory."""
    memory = None
    if about["memory"]:
        if not isinstance(answer, tuple) or len(answer) != 2:
            raise ValueError(f"{about['name']} has a memory, so it has to return: output, memory")
        answer, memory = answer
    if answer is None:
        raise ValueError(f"{about['name']} returns nothing")
    if isinstance(answer, dict):
        return [(str(k), v) for k, v in answer.items()], memory
    if hasattr(answer, "_fields"):
        return list(zip(answer._fields, answer, strict=True)), memory
    if isinstance(answer, tuple):
        return [(f"out{i + 1}", v) for i, v in enumerate(answer)], memory
    return [("out", answer)], memory


def start_memory(fn):
    return copy.deepcopy(inspect.signature(inspect.unwrap(fn)).parameters["memory"].default)


def load(path: Path):
    """The file as a module, in this process."""
    module = types.ModuleType(f"blocks_{path.stem}")
    module.__file__ = str(path)
    exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), module.__dict__)
    return module


class _Plain:
    """A Python function without JAX around it."""

    def __init__(self, path: Path, name: str):
        self.fn = getattr(load(path), name)
        self.about = _signature(name, self.fn, inspect.unwrap(self.fn))
        self.memory = start_memory(self.fn) if self.about["memory"] else None

    def __call__(self, xs, constants, dt) -> list:
        args = arguments(self.about, xs, constants, self.memory, dt)
        out, self.memory = results(self.about, self.fn(**args))
        return [(k, np.atleast_1d(np.asarray(v, float)).ravel()) for k, v in out]


def in_jax(fn, about: dict):
    """The function as (xs, constants, memory, dt) -> ({name: signal}, memory) for JAX."""
    import jax
    import jax.numpy as jnp

    def call(xs, constants, memory, dt):
        out, new = results(about, fn(**arguments(about, xs, constants, memory, dt)))
        if about["memory"]:
            if jax.tree.structure(new) != jax.tree.structure(memory):
                raise ValueError(f"{about['name']}: the memory it returns is built differently")
            new = jax.tree.map(lambda a, b: jnp.asarray(a, b.dtype), new, memory)
            for a, b in zip(jax.tree.leaves(new), jax.tree.leaves(memory), strict=True):
                if a.shape != b.shape:
                    raise ValueError(f"{about['name']}: the memory changes its size, from "
                                     f"{b.shape} to {a.shape}")  # fmt: skip
        like = jnp.result_type(float) if not xs else xs[0].dtype
        return {k: jnp.atleast_1d(jnp.asarray(v, like)).ravel() for k, v in out}, new

    return call


def jax_memory(fn, about: dict, dtype=None):
    import jax
    import jax.numpy as jnp

    if not about["memory"]:
        return ()
    number = lambda x: jnp.asarray(x, dtype or float) if _real(x) else jnp.asarray(x)
    return jax.tree.map(number, start_memory(fn))


def _real(x) -> bool:
    return np.issubdtype(np.asarray(x).dtype, np.floating) or type(x) is int


def _try(path: Path, name: str, sizes: list[int]) -> dict:
    """Sizes of the outputs for inputs of these sizes, and whether JAX can follow the function:
    it has to give the same results there, also when it is called again."""
    rng = np.random.default_rng(1)
    plain = _Plain(path, name)
    about, dt = plain.about, 0.01
    k = [c["value"] for c in about["constants"]]
    inputs = [[0.1 + 0.8 * rng.random(n) for n in sizes] for _ in range(3)]
    expected = [plain(xs, k, dt) for xs in inputs]
    outs = [[n, len(v)] for n, v in expected[0]]
    found = {"outs": outs, "jax": False, "reason": ""}
    if any([[n, len(v)] for n, v in e] != outs for e in expected):
        raise ValueError(f"{name}: the size of its outputs changes from call to call")
    import jax
    import jax.numpy as jnp

    try:
        fn = getattr(load(path), name)
        call, memory, f = jax.jit(in_jax(fn, about)), jax_memory(fn, about), jnp.float32
        for xs, e in zip(inputs, expected, strict=True):
            out, memory = call([f(x) for x in xs], [f(x) for x in k], memory, f(dt))
            for n, v in e:
                if not np.allclose(np.asarray(out[n]), v, rtol=1e-2, atol=1e-3, equal_nan=True):
                    why = "inside JAX it gives other results: global variables, random numbers?"
                    return found | {"reason": why}
        return found | {"jax": True}
    except Exception as e:  # noqa: BLE001 - whatever JAX says about it
        return found | {"reason": _why(e, path)}


def _why(e: Exception, path: Path) -> str:
    kind = type(e).__name__
    text = {
        "TracerBoolConversionError": "it decides with if or while on a signal (JAX: jnp.where)",
        "TracerArrayConversionError": "it uses NumPy on a signal (JAX: jax.numpy)",
        "TracerIntegerConversionError": "it needs a signal as a whole number",
        "ConcretizationTypeError": "it needs the value of a signal, as with float() or math",
        "UnexpectedTracerError": "it keeps a signal outside of the function, use memory",
        "NonConcreteBooleanIndexError": "it picks elements by a condition (JAX: jnp.where)",
    }.get(kind) or f"{kind}: {str(e).splitlines()[0][:200] if str(e) else ''}"
    import traceback

    lines = [f.lineno for f in traceback.extract_tb(e.__traceback__) if f.filename == str(path)]
    return f"line {lines[-1]}: {text}" if lines else text


# ----------------------------------------------------------------------------- as programs
def main(path: str, name: str = ""):
    """In a process of its own: says what the file has, tries a function, or runs one."""
    import os

    out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    sys.stdout.reconfigure(line_buffering=True)
    read, where = sys.stdin.buffer, Path(path)

    def answer(body: bytes, kind=OK):
        out.write(HEAD.pack(kind, len(body)) + body)
        out.flush()

    def fail():
        answer(_reason(path).encode()[:4000], ERROR)

    try:
        plain = _Plain(where, name) if name else None
        answer(json.dumps(plain.about if plain else _python(load(where))).encode())
    except BaseException:  # noqa: BLE001 - whatever the file does, also exit()
        return fail()
    while len(head := read.read(HEAD.size)) == HEAD.size:
        kind, n = HEAD.unpack(head)
        d = np.frombuffer(read.read(4 * n), dtype="<f4").astype(float)
        try:
            if kind == TRY:
                answer(json.dumps(_try(where, name, [int(x) for x in d])).encode())
            elif kind == RESET:
                sizes, plain = [int(x) for x in d], _Plain(where, name)
                answer(b"")
            else:
                if d[0] < 0.5:
                    plain = _Plain(where, name)
                a = 2 + len(plain.about["constants"])
                xs = np.split(d[a:], np.cumsum(sizes)[:-1]) if sizes else []
                y = np.concatenate([v for _, v in plain(xs, list(d[2:a]), float(d[1]))])
                answer(np.asarray(y, "<f4").tobytes())
        except BaseException:  # noqa: BLE001
            fail()


class FunctionProgram(Program):
    """A function that runs outside of the simulation."""

    def __init__(self, path: Path, about: dict | None = None):
        self.path, self.notes = path, ""
        name = about["name"] if about else ""
        if path.suffix == ".cpp":
            exe, self.notes = compile_block(path, name, _wrapper(path, about))
            self._start([str(exe.resolve())], path.resolve().parent)
            return
        run = "import sys; from aircraftsim.control.functions import main; main(*sys.argv[1:])"
        self._start([sys.executable, "-c", run, str(path.resolve()), name], path.resolve().parent)
        try:
            self.about = json.loads(self._answer(START_LIMIT))
        except BaseException:
            self.close()
            raise

    def trial(self, sizes: list[int]) -> dict:
        return json.loads(self._ask(TRY, sizes, 2 * START_LIMIT))

    def prepare(self, sizes: list[int]):
        if self.path.suffix == ".py":
            self._ask(RESET, sizes, START_LIMIT)

    def step(self, data, limit: float = STEP_LIMIT) -> np.ndarray:
        return np.frombuffer(self._ask(STEP, data, limit), dtype="<f4")


_known: dict[tuple, dict] = {}


def about(path: Path) -> dict[str, dict]:
    """All functions of a file and what they want. ``CodeError`` if the file is wrong."""
    key = (str(path.resolve()), path.stat().st_mtime_ns)
    if key not in _known:
        try:
            if path.suffix == ".cpp":
                found = _cpp(path.read_text(encoding="utf-8"))
            else:
                p = FunctionProgram(path)
                found = p.about
                p.close()
        except (CodeError, ValueError) as e:
            _known[key] = {"error": str(e)}
        else:
            _known[key] = {"found": found}
    if "error" in _known[key]:
        raise CodeError(_known[key]["error"])
    return _known[key]["found"]


def tried(path: Path, name: str, sizes: list[int]) -> dict:
    """{outs, jax, reason} of a function for inputs of these sizes."""
    a = about(path)[name]
    if path.suffix == ".cpp":
        return {"outs": a["outs"], "jax": False, "reason": "C++ runs outside JAX"}
    key = (str(path.resolve()), path.stat().st_mtime_ns, name, tuple(sizes))
    if key not in _known:
        p = FunctionProgram(path, a)
        try:
            _known[key] = p.trial(sizes)
        except CodeError as e:
            _known[key] = {"error": str(e)}
        finally:
            p.close()
    if "error" in _known[key]:
        raise CodeError(_known[key]["error"])
    return _known[key]


def listing() -> list[dict]:
    """Every file with its functions, or what is wrong with it."""
    out = []
    for path in sorted(folder().glob("*")) if folder().is_dir() else ():
        try:
            path_of(path.name)
        except CodeError:
            continue
        try:
            found = [{k: v for k, v in a.items() if k != "call"} for a in about(path).values()]
            out.append({"file": path.name, "functions": found, "error": ""})
        except CodeError as e:
            out.append({"file": path.name, "functions": [], "error": str(e)})
    return out


def new(language: str) -> str:
    """A file from a template, for the user to fill in. Never writes over another."""
    source = EXAMPLES / "blocks" / TEMPLATES[language]
    folder().mkdir(parents=True, exist_ok=True)
    to, k = folder() / f"my_filter{source.suffix}", 2
    while to.exists():
        to, k = folder() / f"my_filter_{k}{source.suffix}", k + 1
    shutil.copyfile(source, to)
    return to.name
