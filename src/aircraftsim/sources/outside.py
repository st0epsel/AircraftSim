"""Flying a diagram with programs outside of JAX (C++, Python). The compiled step is cut where a
program is asked: one compiled call goes from the answer through the rest of the diagram, the
physics and the start of the next update to the next question. That is as fast as flight code in
a file; calling back from inside a compiled step costs several times as much.

Everything between two calls is one vector per type of number, for JAX handles arrays singly."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from ..control.channels import unpack
from ..control.loop import commanded_step, observe, padded
from ..control.program import CodeError
from ..sim.crash import contact_peaks


def pack(tree) -> dict:
    found: dict[str, list] = {}
    for x in jax.tree.leaves(tree):
        found.setdefault(str(x.dtype), []).append(jnp.ravel(x))
    return {k: jnp.concatenate(v) for k, v in found.items()}


def unpacked(vectors: dict, like):
    at, out = dict.fromkeys(vectors, 0), []
    leaves, tree = jax.tree.flatten(like)
    for x in leaves:
        k, n = str(x.dtype), int(np.prod(x.shape))
        out.append(vectors[k][at[k] : at[k] + n].reshape(x.shape))
        at[k] += n
    return jax.tree.unflatten(tree, out)


shapes = lambda tree: jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), tree)


class OutsideFlight:
    """One diagram in one aircraft. ``now`` is (state, sensed, memory, command, signals)."""

    def __init__(self, source, code, now, given):
        self.source, self.every, self.level = source, code.every, code.jax.level
        self.plan, self.stages = code.jax.plan, code.jax.plan.stages
        self.fixed = eqx.partition(code.jax, eqx.is_array)[1]
        self.now, self.given = shapes(now), shapes(given)
        self.pack = jax.jit(pack)
        self.unpack = jax.jit(lambda v: unpacked(v, self.now))
        self.begin = jax.jit(lambda v, g: self._begin(v, g))
        self.middle = jax.jit(self._middle, static_argnums=0)
        self.finish = jax.jit(self._finish, static_argnums=(0, 1))
        self.coast = jax.jit(self._coast, static_argnums=0)
        self.last = None  # (state, vectors) after the last frame

    # ``given``: constants, what may be tuned and the ground, the pilot's command, surroundings, key
    def _parts(self, vectors, given):
        numbers, given, cmd, frame, key = unpacked(given, self.given)
        state, sensed, memory, u, signals = unpacked(vectors, self.now)
        diagram = eqx.combine(numbers, self.fixed)
        return diagram, given, cmd, frame, key, [state, sensed, memory, u, signals]

    def _run(self, stage, now, diagram, free, cmd, frame, answer):
        """The blocks of one stage. Returns what is asked at its end."""
        s, sensed, memory, _, signals = now
        src = self.source
        env = src.around(free)
        v = observe(s, sensed, cmd, env, self.every * src.dt, frame)
        plant = (src._with(free), env, s, cmd)
        memory, u, signals, ask = diagram.stage(
            stage, memory, unpack(v), self.every * src.dt, plant, signals, answer
        )
        now[2], now[4] = memory, signals
        if u is not None:
            now[3] = padded(u)
        return ask

    def _begin(self, vectors, given):
        d, free, cmd, frame, _, now = self._parts(vectors, given)
        ask = self._run(0, now, d, free, cmd, frame, None)
        return pack(now), ask

    def _middle(self, stage, vectors, given, answer):
        d, free, cmd, frame, _, now = self._parts(vectors, given)
        ask = self._run(stage, now, d, free, cmd, frame, answer)
        return pack(now), ask

    def _finish(self, n, again, vectors, given, answer, k):
        d, free, cmd, frame, key, now = self._parts(vectors, given)
        self._run(self.stages, now, d, free, cmd, frame, answer)
        seen = now[4]
        out, peaks = self._physics(n, now, free, cmd, jax.random.fold_in(key, k))
        ask = self._run(0, now, d, free, cmd, frame, None) if again else jnp.zeros(0)
        return pack(now), ask, out, peaks, seen

    def _coast(self, n, vectors, given, k):
        _, free, cmd, _, key, now = self._parts(vectors, given)
        out, peaks = self._physics(n, now, free, cmd, jax.random.fold_in(key, k))
        return pack(now), out, peaks, now[4]

    def _physics(self, n, now, free, cmd, key):
        """``n`` steps under the command that is held."""
        src = self.source
        vehicle, env, u = src._with(free), src.around(free), now[3]

        def body(carry, k):
            s, sensed, out = commanded_step(vehicle, env, carry[0], cmd, u, self.level, k, src.dt)
            return (s, sensed), (out, contact_peaks(out))

        carry, (outs, peaks) = jax.lax.scan(body, (now[0], now[1]), jax.random.split(key, n))
        now[0], now[1] = carry
        return jax.tree.map(lambda x: x[-1], outs), jax.tree.map(lambda x: jnp.max(x, 0), peaks)

    # ------------------------------------------------------------------ one frame
    def frame(self, code, now, given, k0: int, n_sub: int):
        """``n_sub`` physics steps, the first of them number ``k0`` since the diagram took over.
        Returns the new ``now``, outputs with the highest contact loads, all signals per step."""
        given = self.pack(given)
        if self.last is not None and self.last[0] is now[0]:
            v = self.last[1]
        else:
            v = self.pack(now)
        k, end, tops, seen, out, ask = k0, k0 + n_sub, [], [], None, None
        if k % self.every:
            n = min(self.every - k % self.every, n_sub)
            v, out, top, x = self.coast(n, v, given, k)
            tops.append(top)
            seen += [x] * n
            k += n
        while k < end:
            if ask is None:
                v, ask = self.begin(v, given)
            for stage in range(1, self.stages):
                v, ask = self.middle(stage, v, given, self._asked(code, stage - 1, ask, k))
            answer = self._asked(code, self.stages - 1, ask, k)
            n = min(self.every, end - k)
            v, ask, out, top, x = self.finish(n, k + n < end, v, given, answer, k)
            tops.append(top)
            seen += [x] * n
            k += n
        now = self.unpack(v)
        self.last = (now[0], v)
        peaks = [jax.device_get(t) for t in tops]
        out["peaks"] = jax.tree.map(lambda *x: np.max(np.stack(x), 0), *peaks)
        return now, out, np.stack([np.asarray(x) for x in seen])

    def _asked(self, code, stage: int, ask, k: int):
        """The answers of all programs of a stage."""
        ask, at, out = np.asarray(ask), 0, []
        for b in self.plan.asked[stage]:
            o, n = self.plan.nodes[b].program(), self.plan.nodes[b].asks
            y, _ = o(ask[at : at + n], k // self.every)
            if o.error:
                raise CodeError(o.error)
            out.append(y)
            at += n
        return np.concatenate(out)
