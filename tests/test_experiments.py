"""Which wind-tunnel points are computed, in which order, and from which flow each starts
(docs/concepts/wind-tunnel.md, sections 2 and 3)."""

import numpy as np
import pytest

from aircraftsim.fdm.models import assembled
from aircraftsim.hangar import build, spec
from aircraftsim.hangar.tunnel import experiments as ex
from aircraftsim.hangar.tunnel import openfoam, states, sweep
from aircraftsim.hangar.tunnel.base import Shape, SolverError
from aircraftsim.hangar.tunnel.fit import fit

from . import hangar_models as models
from .test_tunnel import Fake, ready, wing  # noqa: F401

CRUISE = 15.0


def planned(*rows, off=(), down=False, **kw):
    s, _ = models.wing()
    e = spec.Experiments(rows=[spec.Experiment(**r) for r in rows], off=list(off), down=down)
    return ex.plan(s.model_copy(update={"experiments": e}), True, cruise=CRUISE, **kw)


def test_order_below_and_beyond_the_stall():
    tasks = planned({"alpha": list(ex.ALPHA), "speeds": [20, 10, 15]})
    assert len(tasks) == 36 and len({t.id for t in tasks}) == 36
    by, done = {t.id: t for t in tasks}, set()
    speed = lambda t: t.speed or CRUISE
    for t in tasks:
        assert (t.start is None) == (not done) and (t.start is None or t.start in done)
        done.add(t.id)
        if t.start is None:
            assert t.alpha == ex.FIRST and speed(t) == 10
            continue
        o = by[t.start]
        if abs(t.alpha) > ex.STALL:  # only from the angle just below, at the same speed
            assert speed(o) == speed(t) and 0 < t.alpha - o.alpha <= 4
        else:
            assert abs(o.alpha) <= ex.STALL
            if o.alpha == t.alpha:
                assert speed(o) < speed(t)
    # cruise speed is written without a number, so older results keep their names
    assert "half a4 b0" in by and "half a4 b0 v10" in by and "half a4 b0 v15" not in by


def test_the_way_down_and_points_left_out():
    row = {"alpha": [4, 8, 12, 16]}
    tasks = planned(row, down=True)
    down = [t for t in tasks if t.down]
    assert [t.alpha for t in down] == [12, 8] and tasks[-2:] == down
    assert down[0].start == "half a16 b0" and down[1].start == down[0].id
    assert not any(t.start and t.start.endswith("down") for t in tasks if not t.down)

    left = planned(row, off=["half a12 b0", "nonsense"])
    assert [t.alpha for t in left] == [4, 8, 16] and left[-1].start == "half a8 b0"
    assert len(planned(row, off=["half a12 b0"], everything=True)) == 4
    assert planned(row | {"on": False}) == []
    with pytest.raises(SolverError, match="too many"):
        planned({"alpha": np.arange(-20, 20).tolist(), "beta": np.arange(-10, 10).tolist()})


def test_a_new_shape_starts_from_the_closest_one():
    turn = lambda d: {"alpha": [0, 4], "deflect": {"s1": d, "s2": d}}
    tasks = planned({"alpha": [0, 4]}, turn(10), turn(20))
    first = {t.shape: t for t in reversed(tasks)}
    s1, s2 = (x.id for x in models.wing()[0].surfaces)
    assert first[f"half {s1}+10 {s2}+10"].start == "half a4 b0"
    assert first[f"half {s1}+20 {s2}+20"].start == f"half {s1}+10 {s2}+10 a4 b0"
    whole = planned({"alpha": [4]}, {"alpha": [4], "beta": [5]}, {"alpha": [4], "whole": True})
    assert [t.shape for t in whole] == ["half", "full", "full"]


def test_points_on_a_straight_line():
    a = [-4.0, 0, 2, 4, 6, 8, 10, 12]
    cl = [0.08 * x - 0.02 * max(0, x - 8) ** 2 for x in a]
    rows = [(x, c, 0.02, -0.01 * x) for x, c in zip(a, cl, strict=True)]
    out = ex.straight_enough(rows)
    assert out and set(out) <= {0, 2, 4, 6} and not any(b - a == 2 for a in out for b in out)


def test_flows_are_kept_as_long_as_they_are_needed(wing):  # noqa: F811
    """The solver starts every point from the planned flow, and nothing is left over."""
    s = spec.load("wing")
    rows = [{"alpha": [0, 4, 8, 12, 14], "speeds": [8, 12]},
            {"alpha": [4], "deflect": {"s1": 10, "s2": 10}}]  # fmt: skip
    e = spec.Experiments(rows=[spec.Experiment(**r) for r in rows])
    spec.save(s.model_copy(update={"experiments": e}))
    solver = Fake(wing)
    sweep.run("wing", solver)
    p = sweep.preview("wing", False, "medium")
    starts = [t["start"] for t in p["points"]]
    assert [x and sweep.slug(x) for x in starts] == [x and x[1] for x in solver.starts]
    assert starts.count(None) == 1 and not any(solver.boxes.values())
    assert p["done"] == p["runs"] == 11 and {t["speed"] for t in p["points"]} == {8, 12, None}


def test_the_curve_changes_with_the_speed(wing):  # noqa: F811
    """Less lift and more drag when slow: in the table as a change, smooth and differentiable;
    with a single speed nothing is different from before."""
    import jax
    import jax.numpy as jnp

    def point(alpha, speed, lift=0.0, drag=0.0):
        k = Fake.truth(wing, alpha, 0) + np.array([drag, 0, lift, 0, 0, 0])
        return {"alpha": alpha, "beta": 0.0, "deflect": [], "half": True, "speed": speed,
                "settled": True, "k": k.tolist()}  # fmt: skip

    angles = (-4, 0, 4, 8, 12, 16)
    main = [point(a, 14.0) for a in angles]
    one = fit(wing, main)
    assert one["by_speed"] is None and one["speed"] == 14.0
    two = fit(wing, main + [point(a, 8.0, -0.05, 0.01) for a in angles[1:]])
    assert two["static"] == one["static"] and two["by_speed"]["speeds"] == [8.0, 14.0]
    change = np.array(two["by_speed"]["change"])
    np.testing.assert_allclose(change[1], 0)
    np.testing.assert_allclose(change[0][:, [0, 2]], [[0.01, -0.05]] * change.shape[1], atol=2e-3)

    s, mesh = spec.load("wing"), spec.load_mesh("wing")
    cg = build.total_mass(s, mesh).center
    aero = {n: build.sweep_aero(t, s, cg) for n, t in (("one", one), ("two", two))}
    assert aero["one"].by_speed is None and aero["two"].by_speed is not None
    assert isinstance(aero["two"], assembled.SweepAero)
    grid, table = aero["two"].speed_grid, aero["two"].by_speed
    lift = lambda v: jnp.interp(v, grid, table[:, 8, 2])
    assert float(lift(8.0)) == pytest.approx(-0.05, abs=3e-3) and float(lift(20.0)) == 0
    assert np.isfinite(float(jax.grad(lift)(11.0)))


def test_scaled_flow(tmp_path):
    """Fields in OpenFOAM's format: read, scaled and written without a change to the rest."""
    rng = np.random.default_rng(1)
    u, wall = rng.normal(size=(50, 3)), rng.normal(size=7)
    text = b"FoamFile { format binary; class volVectorField; }\ninternalField   "
    end = b";\nboundaryField { far { type fixedValue; value nonuniform List<scalar> \n7\n("
    raw = text + states.written(u) + end + wall.tobytes() + b"); } }\n"
    (tmp_path / "U").write_bytes(raw)
    np.testing.assert_array_equal(states.read(tmp_path / "U"), u)
    states.scale(tmp_path / "U", tmp_path / "V", 2.0)
    np.testing.assert_array_equal(states.read(tmp_path / "V"), 2 * u)
    new = (tmp_path / "V").read_bytes()
    assert len(new) == len(raw) and (2 * wall).tobytes() in new and new.startswith(text)
    (tmp_path / "k").write_bytes(b"internalField   uniform 0.25;\n")
    np.testing.assert_array_equal(states.read(tmp_path / "k", 3), [0.25] * 3)
    with pytest.raises(ValueError):
        states.read(tmp_path / "k")


def test_streamlines_come_in_pairs():
    """At every station one starts just above and one just below the skin, whatever the shape."""
    from .test_solids import box

    tri = box([0.2, 1.2, 0.02], at=(0, 0, 0.1))
    edge = np.array([[0, y, 0.1] for y in np.linspace(-0.6, 0.6, 9)])
    for half, n in ((True, 24), (False, 42)):
        shape = Shape("x", tri, half, 0.24, 1.2, 0.2, (0, 0, 0), (edge,))
        p, side = openfoam._seeds(shape, np.array([10.0, 0, 0]))
        assert len(p) == 2 * n and list(side[:2]) == [1, -1]
        p = p * openfoam.TURN
        np.testing.assert_allclose(p[::2, :2], p[1::2, :2])
        np.testing.assert_allclose(p[::2, 2], 0.1 - 0.01 - 0.0024, atol=1e-6)  # z points down
        np.testing.assert_allclose(p[1::2, 2], 0.1 + 0.01 + 0.0024, atol=1e-6)
        assert not half or p[:, 1].min() > 0
