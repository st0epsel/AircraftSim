"""A trained network as a C++ header, for flight code on a microcontroller. The header has the
weights as constants (they stay in flash) and one function without a heap. How the features are
made and what the result means is written by hand around it, see ``examples/quad_net.cpp``."""

from __future__ import annotations

from pathlib import Path

import numpy as np

HEAD = """// Weights of a network, written by aircraftsim.control.export. Don't change by hand.
#pragma once
#include <math.h>

namespace {name} {{
constexpr int N_IN = {n_in}, N_OUT = {n_out};
"""
LAYER = """
    // layer {i}: {rows} x {cols}
    for (int r = 0; r < {rows}; r++) {{
        float sum = B{i}[r];
        for (int c = 0; c < {cols}; c++) {{ sum += W{i}[r][c] * x{i}[c]; }}
        x{next}[r] = {act};
    }}"""


def network_header(layers, name: str, last: str = "tanh") -> str:
    """``layers``: ``eqx.nn.Linear`` one after the other, tanh between them. ``last``: ``tanh`` or
    ``linear`` after the last one."""
    num = lambda x: f"{x:.9g}" + ("f" if any(c in f"{x:.9g}" for c in ".en") else ".0f")
    row = lambda v: "{" + ", ".join(num(float(x)) for x in v) + "}"
    ws = [np.asarray(m.weight, np.float32) for m in layers]
    bs = [np.asarray(m.bias, np.float32) for m in layers]
    if not all(np.isfinite(a).all() for a in (*ws, *bs)):
        raise ValueError("the network has weights that are not numbers")
    n_out = ws[-1].shape[0]
    out = [HEAD.format(name=name, n_in=ws[0].shape[1], n_out=n_out)]
    for i, (w, b) in enumerate(zip(ws, bs, strict=True)):
        rows = ",\n    ".join(row(r) for r in w)
        out.append(f"const float W{i}[{w.shape[0]}][{w.shape[1]}] = {{\n    {rows}}};\n")
        out.append(f"const float B{i}[{len(b)}] = {row(b)};\n")
    out.append("\ninline void forward(const float (&x0)[N_IN], float (&out)[N_OUT]) {")
    for i, w in enumerate(ws):
        end = i == len(ws) - 1
        out.append("" if end else f"\n    float x{i + 1}[{w.shape[0]}];")
        act = "sum" if end and last == "linear" else "tanhf(sum)"
        part = LAYER.format(i=i, rows=w.shape[0], cols=w.shape[1], next=i + 1, act=act)
        out.append(part.replace(f"x{i + 1}[r]", "out[r]") if end else part)
    out.append(f"\n}}\n}}  // namespace {name}\n")
    return "".join(out)


def write_header(layers, path: str | Path, last: str = "tanh"):
    path = Path(path)
    path.write_text(network_header(layers, path.stem, last), encoding="utf-8")
