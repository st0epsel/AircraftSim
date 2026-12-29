"""Wind tunnel (docs/concepts/wind-tunnel.md): which points, stop and resume, the fit, and the
OpenFOAM solver itself on a very coarse mesh where it is installed."""

import contextlib
import dataclasses
import gzip
import hashlib
import json
import re
import threading
import time

import numpy as np
import pytest

from aircraftsim.hangar import build, solids, spec
from aircraftsim.hangar.surfaces import edge_lines, lifting_rows, rotate
from aircraftsim.hangar.tunnel import experiments, grid, openfoam, picture, sweep
from aircraftsim.hangar.tunnel.base import (
    RHO,
    Flow,
    Result,
    Shape,
    SolverError,
    Start,
    coefficients,
    lift_and_drag,
)
from aircraftsim.hangar.tunnel.fit import ODD, smooth

from . import hangar_models as models


@pytest.fixture(scope="module")
def ready(tmp_path_factory):
    """A hangar with the test wing and its quick estimate."""
    pytest.importorskip("aerosandbox")
    from aircraftsim.hangar import estimate

    old, root = spec.root(), tmp_path_factory.mktemp("tunnel") / "hangar"
    spec.set_root(root)
    s, mesh = models.wing()
    spec.save(s)
    mesh.save(spec.folder("wing") / "mesh.npz")
    est = estimate.run("wing")
    spec.set_root(old)
    return root, est


@pytest.fixture
def wing(ready, tmp_path):
    import shutil

    root, est = ready
    shutil.copytree(root, tmp_path / "hangar")
    old = spec.root()
    spec.set_root(tmp_path / "hangar")
    yield est
    spec.set_root(old)


class Fake:
    """A solver whose aircraft is the estimate with known differences."""

    name = "openfoam"

    def __init__(self, est, fail=(), unsettled=(), stop_after=None):
        self.est, self.fail, self.unsettled = est, fail, unsettled
        self.stop_after, self.asked, self.meshes = stop_after, [], []
        self.starts, self.boxes, self.last = [], {}, {}

    def prepare(self, shape, folder, progress):
        if shape.key not in self.meshes:
            self.meshes.append(shape.key)
        progress(0.5, "mesh")
        return {"cells": 1000}

    def keep(self, folder, name, only, lane=0):
        box = self.boxes.setdefault(folder.name, set())
        box &= only
        if name:
            box.add(name)

    def kept(self, folder):
        return self.boxes.get(folder.name, set())

    def ready(self, shape, folder):
        return shape.key in self.meshes

    @staticmethod
    def truth(est, alpha, beta, elevons=0.0):
        """10 % less lift, more drag, a moment offset; elevons with 70 % of their force."""
        a, b = np.array(est["alpha_deg"]), np.array(est["beta_deg"])
        t = np.array(est["static"])
        at = lambda y: np.array([np.interp(alpha, a, t[:, y, c]) for c in range(6)])
        j = np.searchsorted(b, beta)
        k = at(j) if b[j] == beta else 0.5 * (at(j - 1) + at(j))
        k = k * np.array([1, 1.2, 0.9, 1.3, 0.9, 0.8]) + np.array([0.005, 0, 0, 0, -0.01, 0])
        if elevons:
            i = est["delta_deg"].index(elevons)
            for table in est["surfaces"].values():
                d = np.array(table)[:, i]
                k = k + 0.7 * np.array([np.interp(alpha, a, d[:, c]) for c in range(6)])
        return k

    def run(self, shape, folder, flow, progress, start=None, lane=0):
        if self.stop_after is not None and len(self.asked) >= self.stop_after:
            raise KeyboardInterrupt
        self.asked.append((shape.key, flow.alpha, flow.beta))
        self.starts.append(start and (start.folder.name, start.name))
        progress(0.5, "computing")
        if (flow.alpha, flow.beta) in self.fail:
            raise SolverError("blew up")
        k = self.truth(self.est, flow.alpha, flow.beta, 10.0 if "p10" in shape.key else 0.0)
        q = 0.5 * RHO * flow.speed**2 * shape.area
        s, c = np.sin(np.radians(flow.alpha)), np.cos(np.radians(flow.alpha))
        force = q * np.array([-k[0] * c + k[2] * s, k[1], -k[0] * s - k[2] * c])
        moment = q * k[3:] * np.array([shape.span, shape.chord, shape.span])
        r = Result(force, moment, flow.alpha not in self.unsettled, 0.01, 100, 60.0)
        np.testing.assert_allclose(coefficients(r, shape, flow)[::2], k[::2], atol=2e-6)
        return r


class Pictures(Fake):
    """With a convergence history and a small picture of the flow."""

    def run(self, shape, folder, flow, progress, start=None, lane=0):
        r = super().run(shape, folder, flow, lambda *a: None, start)
        pos = np.array([[0, 0, 0], [-0.2, 0, 0], [-0.2, 0.5, 0], [0, 0.5, -0.01]])
        skin = picture.Patch(pos, np.array([[0, 1, 2], [0, 2, 3]]), np.array([1, 0, -1.5, 0.25]),
                             np.zeros(4))  # fmt: skip
        r.picture = picture.Picture(100, shape.half, skin, [], [(pos, np.ones(4), -1)])
        h = np.c_[np.arange(1, 201), np.tile(r.force, (200, 1)), np.tile(r.moment, (200, 1))]
        progress(0.7, "140 of at most 200 iterations", history=h, picture=r.picture)
        return r


def unpack(path):
    raw = gzip.decompress(path.read_bytes())
    n = int(np.frombuffer(raw[:4], "<u4")[0])
    head = json.loads(raw[4 : 4 + n])
    return head, {
        k: np.frombuffer(raw, "<" + kind, count, 4 + n + at)
        for k, (kind, at, count) in head["arrays"].items()
    }


def test_plan():
    s, _ = models.wing()
    tasks = sweep.plan(s, even=True, full=False)
    assert len(tasks) == 12 + 1 + 9 and len({t.id for t in tasks}) == len(tasks)
    turned = [t for t in tasks if t.deflect]
    assert len(turned) == 1 and turned[0].shape.startswith("half") and len(turned[0].deflect) == 2
    full = sweep.plan(s, even=True, full=True)
    assert len(full) == 12 + 9 + 3 + 12
    assert all(len(t.deflect) <= 1 for t in full)  # one surface alone, on the whole aircraft
    uneven = sweep.plan(s, even=False, full=False)
    assert {t.beta for t in uneven} == {0, 5, -5, 10, -10, 20, -20}
    drawn = s.model_copy(
        update={"surfaces": [x.model_copy(update={"body": None}) for x in s.surfaces]}
    )
    assert sweep.plan(drawn, even=True, full=False) == tasks  # they take part like the others


def test_turned_surface():
    s, mesh = models.wing()
    right = max(s.surfaces, key=lambda x: x.hinge[0][1])
    tri = mesh.triangles(right.body)
    down = rotate(tri, right.hinge, np.radians(10.0))
    back = tri[..., 0] < tri[..., 0].min() + 0.02
    assert np.all(down[back][:, 2] > tri[back][:, 2])  # trailing edge down: z grows
    np.testing.assert_allclose(rotate(down, right.hinge, np.radians(-10.0)), tri, atol=1e-12)
    whole = sweep.triangles(s, mesh, ((right.id, 10.0),))
    assert np.sum(np.any(whole != sweep.triangles(s, mesh), axis=(1, 2))) <= len(tri)


def test_own_test(wing):
    """A single point at any angles and deflections, without touching the sweep's table."""
    first = Fake(wing, stop_after=2)
    with pytest.raises(KeyboardInterrupt):
        sweep.run("wing", first)
    said = []
    solver = Pictures(wing)
    p = sweep.test(
        "wing", solver, "coarse", 7, 0, {"s1": 10, "s2": 10}, lambda **kw: said.append(kw)
    )
    assert p["k"][2] > 0.3 and solver.asked == [("half_s1p10_s2p10", 7.0, 0.0)]
    sweep.test("wing", solver, "coarse", 7, 0, {"s1": 10, "s2": -10})
    sweep.test("wing", solver, "coarse", 0, 12, {})
    assert [a[0] for a in solver.asked[1:]] == ["full_s1p10_s2m10", "full"]
    out = sweep.preview("wing", False, "medium")
    assert out["done"] == 2 and [t["mesh"] for t in out["tests"]] == ["coarse"] * 3
    assert out["tests"][0]["flow"] == "test_coarse_half_s1p10_s2p10_a7_b0"
    assert any(x.get("now") and x["now"].get("CL") for x in said) and said[-1]["now"] is None
    for bad in ({"nose": 5}, {"s1": 80}):
        with pytest.raises(SolverError):
            sweep.test("wing", solver, "coarse", 0, 0, bad)
    # the shape has changed: the tests are of another aircraft
    s = spec.load("wing")
    spec.save(s.model_copy(update={"surfaces": s.surfaces[:1]}))
    assert sweep.preview("wing", False, "medium")["tests"] == []


def test_points_and_pictures_for_the_page(wing):
    said = []
    solver = Pictures(wing, fail=[(14, 0)], unsettled=(16,))
    sweep.run("wing", solver, say=lambda **kw: said.append(kw))
    out = sweep.preview("wing", False, "medium")
    state = {p["id"]: p for p in out["points"]}
    assert len(state) == out["runs"] == 22
    assert state["half a14 b0"]["state"] == "failed" and state["half a14 b0"]["error"] == "blew up"
    assert state["half a16 b0"]["state"] == "unsettled" and state["half a4 b0"]["state"] == "done"
    turned = next(p for p in out["points"] if p["deflect"])
    assert (
        turned["deflect"] == [["s1", 10.0], ["s2", 10.0]]
        and turned["CL"] > state["half a4 b0"]["CL"]
    )
    now = [x["now"] for x in said if x.get("now")]
    assert now[-1]["picture"] >= 1 and len(now[-1]["n"]) == len(now[-1]["CL"]) == 120
    head, arrays = unpack(
        spec.folder("wing") / f"cfd/flow/{state['half am4 b0'.replace('am', 'a-')]['flow']}.bin"
    )
    assert head["alpha"] == -4 and head["half"] and "live" not in head
    np.testing.assert_allclose(arrays["skin.cp"] / 1000, [1.0, 0.0, -1.5, 0.25])
    assert arrays["skin.tri"].max() == 3 and len(arrays["lines.start"]) == 2


def test_picture_from_files(tmp_path):
    """The text format that OpenFOAM writes, with polygons of different size."""
    f = tmp_path / "skin.vtk"
    f.write_text(
        "# vtk DataFile Version 2.0\nsampleSurface\nASCII\nDATASET POLYDATA\nPOINTS 6 float\n"
        "0 0 0 1 0 0 1 1 0\n0 1 0 2 0.5 0 9 9 9\nPOLYGONS 2 9\n4 0 1 2 3\n3 1 4 2\n"
        "POINT_DATA 6\nFIELD attributes 2\np 1 6 float\n50 0 -50 0 0 0\n"
        "U 3 6 float\n10 0 0 0 0 0 0 10 0\n0 0 5 0 0 0 1 1 1\n"
    )
    d = picture.read_vtk(f)
    p = picture.patch(d, np.array([-1, 1, -1]), 10.0)
    assert len(p.pos) == 5 and len(p.tri) == 3  # a square and a triangle; the last point is unused
    np.testing.assert_allclose(p.cp, [1, 0, -1, 0, 0])
    np.testing.assert_allclose(p.speed, [1, 0, 1, 0.5, 0])
    np.testing.assert_allclose(p.pos[1], [-1, 0, 0])
    box = np.array([[-1.5, -1, -1], [0.5, 2, 1]])
    assert len(picture.patch(d, np.array([-1, 1, -1]), 10.0, box).tri) == 2
    t = np.linspace(0, 6, 400)
    line = np.stack([t, np.sin(t), 0 * t], 1)
    keep = picture._simplify(line, 0.01)
    assert 10 < len(keep) < 60
    back = np.interp(t, line[keep, 0], line[keep, 1])
    assert np.abs(back - line[:, 1]).max() < 0.015  # (measured upwards, not across)


def test_sweep_recovers_the_true_aircraft(wing):
    said = []
    solver = Fake(wing)
    points = sweep.run("wing", solver, say=lambda **kw: said.append(kw))
    assert len(points) == 22 == len(solver.asked)
    assert said[-1]["progress"] == 1.0 and any("sideslip" in x.get("text", "") for x in said)
    assert len(solver.meshes) == 3  # half, full, deflected
    aero = spec.load_aero("wing", "tunnel")
    a, b = aero["alpha_deg"], aero["beta_deg"]
    static = np.array(aero["static"])
    for alpha, beta in ((0, 0), (4, 0), (12, 0), (20, 0), (0, 10), (6, 10), (6, -10), (12, 20)):
        j = b.index(beta) if beta in b else None
        got = static[a.index(alpha)][j] if j is not None else None
        if got is None:  # between two columns
            hi = int(np.searchsorted(b, beta))
            w = (beta - b[hi - 1]) / (b[hi] - b[hi - 1])
            got = (1 - w) * static[a.index(alpha)][hi - 1] + w * static[a.index(alpha)][hi]
        want = Fake.truth(wing, alpha, abs(beta)) * (ODD if beta < 0 else 1)
        off = np.abs(got - want)
        assert np.all(off < [2e-3, 3e-3, 8e-3, 1e-3, 3e-3, 1e-3]), (alpha, beta, off, want)
    np.testing.assert_allclose(static[:, ::-1] * ODD, static, atol=1e-5)  # still symmetric
    for f in aero["factors"].values():
        np.testing.assert_allclose(f, 0.7, atol=0.02)
    assert aero["slope_ratio"] == pytest.approx(0.9, abs=0.02)
    assert not aero["notes"] and len(aero["points"]) == 12

    s = spec.load("wing")
    spec.save(s.model_copy(update={"aero": "tunnel"}))
    r = build.report(spec.load("wing"), spec.load_mesh("wing"))
    assert r["ready"] and r["aero_source"] == "tunnel" and not r["aero_outdated"], r


def test_stop_resume_and_failed_points(wing):
    first = Fake(wing, stop_after=8)
    with pytest.raises(KeyboardInterrupt):
        sweep.run("wing", first)
    assert spec.load_aero("wing", "tunnel")["source"] == "tunnel"  # already usable
    p = sweep.preview("wing", False, "medium")
    assert p["runs"] == 22 and p["done"] == 8 and p["minutes"] > 0

    second = Fake(wing, fail=[(14, 0)], unsettled=(16, 20))
    points = sweep.run("wing", second)
    assert len(second.asked) == 14 and not set(first.asked) & set(second.asked)
    assert points["half a14 b0"]["error"] == "blew up"
    aero = spec.load_aero("wing", "tunnel")
    assert "2 of 21 wind-tunnel points didn't settle, from 16°" in aero["notes"][0]
    p = sweep.preview("wing", False, "medium")
    assert p["done"] == 21 and p["failed"] == 1 and p["unsettled"] == 2
    third = Fake(wing)
    sweep.run("wing", third)
    assert third.asked == [("half", 14, 0)]  # only the failed one, once more
    fourth = Fake(wing)
    sweep.run("wing", fourth)
    assert not fourth.asked

    # another mesh size, or another shape, starts afresh
    assert sweep.preview("wing", False, "fine")["done"] == 0
    s = spec.load("wing")
    moved = s.surfaces[0].model_copy(update={"hinge": ((-0.2, -0.5, 0), (-0.2, -0.1, 0))})
    spec.save(s.model_copy(update={"surfaces": [moved, *s.surfaces[1:]]}))
    assert sweep.preview("wing", False, "medium")["done"] == 0


class Slow(Fake):
    """Several lanes: records what overlaps and checks the rules while it happens."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.lock, self.now, self.most, self.used = threading.Lock(), {}, 0, []
        self.building, self.stopped = set(), False

    def prepare(self, shape, folder, progress):
        with self.lock:
            assert shape.key not in self.building, "two lanes built the same mesh"
            new = shape.key not in self.meshes
            if new:
                self.building.add(shape.key)
        if new:
            time.sleep(0.05)
        with self.lock:
            self.building.discard(shape.key)
            return super().prepare(shape, folder, progress)

    def run(self, shape, folder, flow, progress, start=None, lane=0):
        with self.lock:
            assert lane not in self.now, "a lane computes one point at a time"
            assert start is None or start.name in self.kept(start.folder)
            self.now[lane] = flow
            self.most = max(self.most, len(self.now))
            self.used.append((shape.key, flow.alpha, flow.beta, start and start.name, lane))
        try:
            time.sleep(0.03 + 0.02 * lane)
            with self.lock:
                return super().run(shape, folder, flow, progress, start)
        finally:
            with self.lock:
                del self.now[lane]

    def stop(self):
        self.stopped = True


def test_several_points_at_once(wing):
    one = sweep.run("wing", Fake(wing))
    table = spec.load_aero("wing", "tunnel")
    (spec.folder("wing") / "cfd/sweep.json").unlink()
    solver, said = Slow(wing), []
    many = sweep.run("wing", solver, say=lambda **kw: said.append(kw), parallel=3)
    assert solver.most >= 2 and {u[4] for u in solver.used} == {0, 1, 2}
    assert sorted(solver.asked) == sorted(set(solver.asked)) and len(solver.asked) == 22
    # the same points with the same results, whatever the order
    assert {i: p["k"] for i, p in many.items()} == {i: p["k"] for i, p in one.items()}
    np.testing.assert_allclose(spec.load_aero("wing", "tunnel")["static"], table["static"])
    # beyond the stall every point still comes from the angle just below, in this order
    way = [u for u in solver.used if u[0] == "half" and u[1] >= 10]
    assert [u[1] for u in way] == [10, 12, 14, 16, 20]
    assert [u[3] for u in way[1:]] == [f"half_a{a}_b0" for a in (10, 12, 14, 16)]
    assert any(x.get("others") for x in said) and not any(solver.boxes.values())
    assert {x["now"]["live"] for x in said if x.get("now")} <= {"live", "live1", "live2"}
    assert said[-1] == {"progress": 1.0, "points": 22, "text": "Done", "now": None, "others": []}


def test_how_many_points_at_once(monkeypatch):
    monkeypatch.setattr(openfoam.os, "cpu_count", lambda: 8)
    for cores, per_point in ((2, 2), (4, 4), (8, 4), (32, 8)):
        monkeypatch.setattr(openfoam, "cores", lambda n=cores: n)
        assert openfoam.processes() == per_point
    assert openfoam.lanes(1.7e6, 4, memory=13) == 2  # eight threads
    assert openfoam.lanes(1.7e6, 4, memory=7) == 1  # not enough memory for two
    assert openfoam.lanes(4e5, 1, memory=60) == openfoam.MOST_LANES
    assert openfoam.lanes(1e8, 4, memory=8) == 1  # at least one


def test_stop_and_failures_with_several_points(wing):
    first = Slow(wing, stop_after=6)
    with pytest.raises(KeyboardInterrupt):
        sweep.run("wing", first, parallel=3)
    assert first.stopped and not first.now  # nothing runs on
    done = sweep.preview("wing", False, "medium")["done"]
    assert 4 <= done <= 6
    second = Slow(wing, fail=[(12, 0)])
    points = sweep.run("wing", second, parallel=2)
    assert len(second.asked) == 22 - done and points["half a12 b0"]["error"] == "blew up"
    assert "k" in points["half a14 b0"]  # goes on from 10°

    class Broken(Slow):
        def run(self, shape, folder, flow, *a):
            raise SolverError("no")

    sweep._path("wing").unlink()
    with pytest.raises(SolverError, match="three points failed"):
        sweep.run("wing", Broken(wing), parallel=3)


def test_gives_up_when_nothing_works(wing):
    class Broken(Fake):
        def run(self, *a):
            self.asked.append(a)
            raise SolverError("no")

    solver = Broken(wing)
    with pytest.raises(SolverError, match="three points failed"):
        sweep.run("wing", solver)
    assert len(solver.asked) == 3


def test_a_bad_mesh_costs_only_its_points(wing):
    class NoFlaps(Fake):
        def prepare(self, shape, folder, progress):
            if "p10" in shape.key:
                raise SolverError("the mesh came out empty")
            return super().prepare(shape, folder, progress)

    points = sweep.run("wing", NoFlaps(wing))
    assert sum("k" in p for p in points.values()) == 21
    assert not spec.load_aero("wing", "tunnel")["factors"]

    class NoMesh(Fake):
        def prepare(self, *a):
            raise SolverError("the mesh came out empty")

    sweep._path("wing").unlink()
    with pytest.raises(SolverError, match="came out empty"):
        sweep.run("wing", NoMesh(wing))


def test_full_table(wing):
    """One surface alone on the whole aircraft: its table and its partner's take over what the
    solver finds at every deflection, whatever an earlier single run said."""

    class Detailed(Fake):
        """Elevons whose effect fades with the deflection: 80 % at 10 degrees, 50 % at 20."""

        def run(self, shape, folder, flow, progress, start=None, lane=0):
            r = super().run(shape, folder, flow, progress, start)
            if m := re.search(r"_(s\d)([pm])(\d+)$", shape.key):
                deg = int(m[3]) * (1 if m[2] == "p" else -1)
                table = np.array(self.est["surfaces"][m[1]])[:, self.est["delta_deg"].index(deg)]
                d = [np.interp(flow.alpha, self.est["alpha_deg"], c) for c in table.T]
                d = np.array(d) * {10: 0.8, 20: 0.5}[abs(deg)]
                k = self.truth(self.est, flow.alpha, 0) + d
                q = 0.5 * RHO * flow.speed**2 * shape.area
                s, c = np.sin(np.radians(flow.alpha)), np.cos(np.radians(flow.alpha))
                r.force = q * np.array([-k[0] * c + k[2] * s, k[1], -k[0] * s - k[2] * c])
                r.moment = q * k[3:] * np.array([shape.span, shape.chord, shape.span])
            return r

    sweep.run("wing", Detailed(wing), full=False)
    solver = Detailed(wing)
    points = sweep.run("wing", solver, full=True)
    assert len(solver.asked) == 3 + 12  # the others are known already
    assert len(points) == 22 + 15
    aero = spec.load_aero("wing", "tunnel")
    a, d = aero["alpha_deg"], aero["delta_deg"]
    for i, table in aero["surfaces"].items():
        got, old = np.array(table), np.array(wing["surfaces"][i])
        for deg, share in ((10.0, 0.8), (-20.0, 0.5), (0.0, 1.0)):
            for alpha in (0.0, 8.0, 14.0):
                at = (a.index(alpha), d.index(deg))
                np.testing.assert_allclose(got[at], share * old[at], atol=2e-3)
        assert 0.5 < aero["factors"][i][0] < 0.8
    s1, s2 = (np.array(t) for t in aero["surfaces"].values())
    np.testing.assert_allclose(s2, s1 * ODD, atol=1e-5)


def test_one_at_a_time(wing):
    with sweep._only_one("wing"), pytest.raises(SolverError, match="already running"):
        sweep.run("wing", Fake(wing))


AREA = np.array([0.01, 0.02, 0.03])  # from the front, the side and the top


class Bluff:
    """A solver that knows the answer for a body without a wing: drag of three plates."""

    name = "openfoam"

    def prepare(self, shape, folder, progress):
        return {"cells": 1}

    def run(self, shape, folder, flow, progress, start=None, lane=0):
        v = flow.motion
        return Result(-0.5 * RHO * flow.speed**2 * AREA * v * np.abs(v), np.zeros(3))

    def keep(self, folder, name, only, lane=0):
        pass

    def kept(self, folder):
        return set()


@pytest.fixture
def quad(tmp_path):
    old = spec.root()
    spec.set_root(tmp_path)
    s = models.quad()
    _, mesh = models.wing()  # any model will do
    s = s.model_copy(update={"bodies": [spec.Body(name=n) for n in mesh.names]})
    spec.save(s)
    mesh.save(spec.folder("quad") / "mesh.npz")
    yield s, mesh
    spec.set_root(old)


def test_a_quad_is_blown_at_from_everywhere(quad):
    """Its table covers every direction (docs/concepts/wind-tunnel.md, "Without a wing")."""
    from aircraftsim.fdm.rigid_body import RigidBodyState
    from aircraftsim.fdm.types import Environment
    from aircraftsim.fdm.vehicle import air_data

    s, mesh = quad
    todo = experiments.plan(s, True)
    assert len(todo) == 17 and {abs(t.alpha) for t in todo} >= {0.0, 90.0, 180.0}
    sweep.run("quad", Bluff())
    aero = spec.load_aero("quad", "tunnel")
    np.testing.assert_allclose(build.drag_areas(s, mesh, aero), AREA, rtol=0.01)
    spec.save(s.model_copy(update={"aero": "tunnel"}))
    v = build.entry("quad").build(battery=False)
    rng, env = np.random.default_rng(1), Environment.make(origin_alt=0.0)
    for d in rng.normal(size=(20, 3)):
        d /= np.linalg.norm(d)
        ad = air_data(RigidBodyState.make(pos=(0, 0, -50.0), vel=tuple(12 * d)), env, np.zeros(3))
        force = v.aero.forces_moments(ad, np.zeros(3), None, 50.0)[0]
        q = 0.5 * float(ad.rho) * 144
        assert np.abs(np.asarray(force) / q + AREA * d * np.abs(d)).max() < 0.08 * AREA.max()


def test_turning_the_direction_of_flight_keeps_finished_points(quad):
    s, _ = quad
    assert experiments.true_angles(s, 10.0, 5.0) == pytest.approx((10.0, 5.0))
    turned = s.model_copy(update={"flight_direction": (0.0, 30.0, 0.0)})
    # A quad that flies with its nose 30 degrees down moves towards its own top: air from above.
    a, b = experiments.true_angles(turned, 0.0, 0.0)
    assert a == pytest.approx(-30.0) and b == pytest.approx(0.0, abs=1e-6)
    for x in ((20.0, 10.0), (-60.0, 40.0), (150.0, -5.0)):
        there = experiments.true_angles(turned, *x)
        assert experiments.seen_angles(turned, *there) == pytest.approx(x, abs=1e-6)
    sweep.run("quad", Bluff(), "coarse")
    state = json.loads((spec.folder("quad") / "cfd" / "sweep.json").read_text())
    spec.save(turned)
    shown = sweep.preview("quad", False, "coarse")
    assert len(state["points"]) == 17
    old = {p["id"]: p for p in shown["points"] if p["id"] in state["points"]}
    assert len(old) == 17 and any(p["seen"] != [p["alpha"], p["beta"]] for p in old.values())


def test_smooth():
    grid = np.arange(-14.0, 27, 2)
    x = np.array([-8.0, -4, 0, 4, 9, 20])
    y = np.stack([0.1 * x, x**2], 1)
    out = smooth(grid, x, y, np.ones(6), stiff=1e-6)
    np.testing.assert_allclose(out[(grid >= -8) & (grid <= 20), 0], 0.1 * grid[3:18], atol=1e-3)
    assert np.all(out[grid < -8] == out[3]) and np.all(out[grid > 20] == out[17])
    bumpy = y[:, :1] + np.array([0, 0, 0, 1.0, 0, 0])[:, None]
    weak = smooth(grid, x, bumpy, [1, 1, 1, 0.01, 1, 1])
    assert abs(weak[9, 0] - 0.4) < 0.5  # an uncertain point pulls less


# -------------------------------------------------------------------------------- OpenFOAM
def test_history(tmp_path):
    f = tmp_path / "forces.dat"
    f.write_text(
        "# Time forces(pressure viscous) moments(pressure viscous)\n"
        "1 ((1 2 3) (0.1 0.2 0.3)) ((4 5 6) (0.4 0.5 0.6))\n2 ((1 2 3) (0.1 0"
    )
    shape = Shape("x", None, False, 1, 1, 1, (0, 0, 0))
    np.testing.assert_allclose(openfoam._history(f, shape), [[1, -1.1, 2.2, -3.3, -4.4, 5.5, -6.6]])
    half = Shape("x", None, True, 1, 1, 1, (0, 0, 0))
    np.testing.assert_allclose(openfoam._history(f, half), [[1, -2.2, 0, -6.6, 0, 11, 0]])
    assert openfoam._history(tmp_path / "nothing", shape).shape == (0, 7)


def test_when_a_point_is_finished():
    """Calm, or fluttering around an average that stays; not while the average still moves."""
    shape, flow = Shape("x", None, False, 1, 1, 1, (0, 0, 0)), Flow(10, 0)
    q = 0.5 * RHO * 100
    n = np.arange(1, 401.0)

    def history(lift):
        return np.c_[n, -0.05 * q + 0 * n, 0 * n, -lift * q, 0 * n, -0.1 * q + 0 * n, 0 * n]

    calm = history(0.6 + 0.3 * np.exp(-n / 40))
    flutter = history(0.9 + 0.03 * np.sin(n / 7))
    drifting = history(0.9 + 0.03 * np.sin(n / 7) + 0.0004 * n)
    wild = history(0.9 + 0.2 * np.sin(n / 7))
    rules = openfoam._settled, openfoam._steady_on_average
    got = [tuple(f(h, shape, flow) for f in rules) for h in (calm, flutter, drifting, wild)]
    assert got == [(True, True), (False, True), (False, False), (False, False)]
    assert not openfoam._steady_on_average(flutter[:200], shape, flow)


def _plank(root, tip, chord, upright=False):
    """A plain wing, tail or fin: a flat wedge with a sharp rear, from its root to its tip."""
    f = np.array([[0, 0], [-0.1, 0.05], [-0.5, 0.05], [-1, 0], [-0.5, -0.05], [-0.1, -0.05]])
    f, zero, n = f * chord, np.zeros(6), 6
    ring = np.c_[f[:, 0], f[:, 1], zero] if upright else np.c_[f[:, 0], zero, f[:, 1]]
    a, b = np.array(root) + ring, np.array(tip) + ring
    tri = [t for i in range(n) for j in [(i + 1) % n]
           for t in ([a[i], a[j], b[j]], [a[i], b[j], b[i]])]  # fmt: skip
    tri += [[a[0], a[i + 1], a[i]] for i in range(1, n - 1)]
    tri += [[b[0], b[i], b[i + 1]] for i in range(1, n - 1)]
    return sweep.outward(np.array(tri))


def test_edges_of_a_conventional_aircraft():
    """Wing, tail and fin in one piece: each has edges of its own, whichever way the normals
    point, and the trailing edge is found though nothing looks backwards there."""
    wing = _plank((-0.3, 0, 0), (-0.5, 0.8, -0.08), 0.2)
    tail = _plank((-1.0, 0.002, -0.02), (-1.05, 0.3, -0.02), 0.1)
    fin = _plank((-1.0, 0.001, -0.05), (-1.1, 0.001, -0.25), 0.12, upright=True)
    whole = np.concatenate([wing, tail, fin])
    for tri in (whole, np.concatenate([wing[:, ::-1], tail, fin])):
        lead, trail = edge_lines(tri, 0.004)
        for x, chord in ((lead, 0), (trail, 1)):
            m = x[:, 1]
            on = {"wing": m[(m[:, 0] > -0.75)], "tail": m[(m[:, 0] < -0.9) & (m[:, 1] > 0.02)],
                  "fin": m[m[:, 2] < -0.06][m[m[:, 2] < -0.06][:, 0] < -0.9]}  # fmt: skip
            w, t, f = on["wing"], on["tail"], on["fin"]
            s = w[:, 1] / 0.8
            np.testing.assert_allclose(w[:, 0], -0.3 - 0.2 * s - 0.2 * chord, atol=1e-6)
            assert np.ptp(s) > 0.98 and np.diff(np.sort(s)).max() < 0.01
            s = (t[:, 1] - 0.002) / 0.298
            np.testing.assert_allclose(t[:, 0], -1.0 - 0.05 * s - 0.1 * chord, atol=1e-6)
            s = (-0.05 - f[:, 2]) / 0.2
            np.testing.assert_allclose(f[:, 0], -1.0 - 0.1 * s - 0.12 * chord, atol=1e-6)
            assert len(t) > 60 and len(f) > 40
            # and no line leads from the wing to the tail
            assert np.linalg.norm(x[:, 1] - x[:, 0], axis=1).max() < 0.013
    half = edge_lines(whole, 0.004, from_y=0.4)[0]
    assert half[:, 1, 1].min() >= 0.4
    middle = _plank((-1.0, 0, -0.05), (-1.1, 0, -0.25), 0.12, upright=True)
    assert len(edge_lines(middle, 0.004, from_y=0.0)[1]) > 40  # a fin on the symmetry plane
    assert len(edge_lines(whole[:0], 0.004)[0]) == 0


def test_edges_follow_a_deflected_flap():
    wing = _plank((0, 0, 0), (0, 0.6, 0), 0.2)
    flap = spec.Surface(id="f", name="Flap", hinge=((-0.15, 0.2, 0.0), (-0.15, 0.4, 0.0)))
    down = solids.cut(wing, [flap]).turned({"f": 20})
    _, trail = edge_lines(down, 0.004)
    y, z = trail[:, 1, 1], trail[:, 1, 2]
    inside = (y > 0.21) & (y < 0.39)
    np.testing.assert_allclose(z[inside], 0.05 * np.sin(np.radians(20)), atol=1e-3)
    np.testing.assert_allclose(z[(y < 0.19) | (y > 0.41)], 0, atol=1e-4)


def test_thin_edges():
    """A wedge with a rounded, 1 mm thick rear: found there, not on the flanks nor at the front."""
    x = np.r_[np.linspace(0.2, 0.01, 40), 0.004, 0.001, 0.0002, 0]
    half = np.r_[np.linspace(0.02, 0.0008, 40), 0.0006, 0.0005, 0.0003, 0]
    ring = np.concatenate([np.c_[x, half], np.c_[x, -half][-2::-1]])
    a, b = (np.c_[ring[:, 0], np.full(len(ring), y), ring[:, 1]] for y in (0, 0.1))
    i, j = np.arange(len(ring)), np.roll(np.arange(len(ring)), -1)
    tri = np.concatenate([np.stack([a[i], a[j], b[j]], 1), np.stack([a[i], b[j], b[i]], 1)])
    for t in (tri, tri[:, ::-1]):  # outwards only counts for a body, not for the gap in a mould
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        out = np.sum(n[:, 2] * t[:, :, 2].mean(1)) > 0
        p = openfoam.thin_edges(t, 0.0017)
        if out:
            assert len(p) > 100 and p[:, 0].max() < 0.012
            assert np.ptp(p[:, 1]) > 0.095  # along the whole edge
        else:
            assert not len(p)
    assert not len(openfoam.thin_edges(tri[:0], 0.0017))


def _box(size, at=(0, 0, 0)):
    c = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)]) - [1, 0.5, 0.5]
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    tri = np.array([[c[a], c[b], c[d]] for q in quads
                    for a, b, d in ((q[0], q[1], q[2]), (q[0], q[2], q[3]))])  # fmt: skip
    return sweep.outward(tri * size + np.array(at))


def test_faces_by_their_angle_to_the_wind():
    """Every face between the box's front (0 degrees), its sides (90) and its back."""
    body = grid.Body(_box([0.3, 0.4, 0.05]), 0.3)
    area = lambda angle, rear: body.normals[1][
        body.facing(spec.Facing(angle=angle, finer=1), rear)
    ].sum()
    assert area(10, False) == area(85, False) == pytest.approx(0.4 * 0.05)
    assert area(10, True) == pytest.approx(0.4 * 0.05)
    # swept by 30 degrees, even the foremost face is 30 degrees off
    tri = body.tri.copy()
    tri[:, :, 0] -= np.tan(np.radians(30)) * tri[:, :, 1]
    nose = lambda a: grid.Body(tri, 0.3).facing(spec.Facing(angle=a, finer=1)).any()
    assert not nose(29.9) and nose(30.1)
    # a sharp rear has no face that looks back, but it has a line
    swept = grid.Body(_plank((0, 0, 0), (-0.5, 1, 0), 0.2), 0.2)
    assert not swept.facing(spec.Facing(angle=45, finer=1), rear=True).any()
    assert len(swept.lines[1]) > 100
    g = grid.preset("medium", body)
    found = grid.refined(g, body)
    assert len(found["front0"]) == 2 and len(found["front1"]) == 0  # each face only once


def test_stall_areas_of_wing_tail_and_fin():
    """The rear part of every lifting surface, in one piece or not: of the main wing its upper
    side, of tail and fin both. A fuselage is none, though its slices look like sections."""
    wing = [_plank((-0.3, 0.03 * s, 0), (-0.4, 0.8 * s, -0.08), 0.2) for s in (1, -1)]
    tail = [_plank((-1.0, 0, -0.02), (-1.05, 0.3 * s, -0.02), 0.1) for s in (1, -1)]
    fin = _plank((-0.98, 0.001, -0.05), (-1.08, 0.001, -0.25), 0.12, upright=True)
    vee = [_plank((-1.0, 0.03 * s, -0.02), (-1.05, 0.2 * s, -0.17), 0.1) for s in (1, -1)]
    pod = _box([1.1, 0.05, 0.05])
    for others, sides in ((tail + [fin], 2), (vee, 2)):
        body = grid.Body(np.concatenate([*wing, *others, pod]), 0.2)
        main, *rest = body.stall(spec.Stall(start=0.3))
        assert main.main and not any(a.main for a in rest) and rest
        assert main.chord == pytest.approx(0.2, rel=0.02) and main.height == 0.15 * main.chord
        y, z = main.seg[:, :, 1], main.seg[:, :, 2]
        assert y.max() > 0.78 and y.min() < -0.78  # both halves, though apart
        assert np.all(z <= -0.1 * (np.abs(y) - 0.03) / 0.77 * 0.8 + 1e-6)  # upwards is negative
        x_le = -0.3 - 0.1 * (np.abs(y) - 0.03) / 0.77
        behind = (x_le - main.seg[:, :, 0]) / 0.2
        assert behind.mean(1).min() > 0.29 and behind.max() == pytest.approx(1, abs=1e-6)
        other = np.concatenate([a.seg for a in rest])
        assert other[:, :, 0].max() < -0.9  # nothing on the fuselage
        # as much skin above as below, or left as right
        more = body.stall(spec.Stall(start=0.3, below=True))
        assert more[0].skin == pytest.approx(sides * main.skin, rel=0.1)
        assert sum(a.skin for a in more[1:]) == pytest.approx(sum(a.skin for a in rest))
    names = [r.upright for r in grid.Body(np.concatenate([*wing, *tail, fin, pod]), 0.2).rows]
    assert names.count(True) == 1 and names.count(False) in (2, 3)
    assert lifting_rows(np.zeros((0, 3, 3)), 0.01) == []


def test_stall_areas_with_a_control_surface():
    """A wing with a flap cut out of it is still one surface."""
    wing = _plank((0, 0, 0), (0, 0.6, 0), 0.2)
    flap = spec.Surface(id="f", name="Flap", hinge=((-0.15, 0.2, 0.0), (-0.15, 0.4, 0.0)))
    for angle in (0, 20, -20):
        body = grid.Body(solids.cut(wing, [flap]).turned({"f": angle}), 0.2)
        (area,) = body.stall(spec.Stall())
        assert area.main and np.ptp(area.seg[:, :, 1]) > 0.57


def test_stall_setting_in_the_mesh(wing, tmp_path):
    """It reaches the mesher, the forecast and the table, and without it nothing changes: results
    from before there was the setting stay valid."""
    body = sweep._body(spec.load("wing"), spec.load_mesh("wing"))
    g = grid.preset("medium", body)
    old = g.model_dump(exclude={"memory", "stall"})
    text = json.dumps([grid.METHOD, old], sort_keys=True)
    assert grid.digest(g) == hashlib.sha1(text.encode()).hexdigest()[:8]
    fine = g.model_copy(update={"stall": spec.Stall(finer=2, start=0, height=0.2)})
    assert grid.digest(fine) != grid.digest(g)
    assert grid.guess(fine, body)["whole"] > 1.1 * grid.guess(g, body)["whole"]
    zone = next(z for z in grid.zones(fine, body) if z["name"] == "Stall, main wing")
    assert zone["size"] == pytest.approx(g.surface / 4, rel=0.01)
    assert "stall" in grid.refined(fine, body) and "stall" not in grid.refined(g, body)
    shape = sweep.Shape("x", body.tri, True, 0.3, 1.2, 0.2, (0, 0, 0))
    for settings, there in ((fine, True), (g, False)):
        folder = tmp_path / str(there)
        openfoam.write_case(shape, folder, settings, 1)
        said = (folder / "system/snappyHexMeshDict").read_text()
        assert ("stall0 { mode distance; levels ((" in said) == there
        assert (folder / "constant/geometry/stall0.stl").is_file() == there


def test_box_of_air():
    """As far as asked for on every side, whole cells, and half of it is half of the whole."""
    body = grid.Body(_box([0.5, 2.0, 0.1], at=(0, 0, 0.3)), 0.4)
    g = spec.Grid(base=130)
    for half in (False, True):
        a, n = grid.domain(g, body, half)
        b = a + n * 0.13
        p = body.tri.reshape(-1, 3) * grid.TURN
        lo, hi = p.min(0), p.max(0)
        want = np.array([[2, 1.5, 1.5], [4, 1.5, 1.5]]) * 2.0  # spans of 2 m
        room = np.stack([lo - a, b - hi])
        if half:
            assert a[1] == 0
            room[0, 1] = room[1, 1]
        assert np.all(room >= want - 1e-9) and np.all(room < want + 2 * 0.13)
    whole, part = grid.domain(g, body, False), grid.domain(g, body, True)
    assert whole[1][1] == 2 * part[1][1] and whole[0][1] == pytest.approx(-0.13 * part[1][1])


def test_mesh_settings(wing):
    """Own settings: kept in the file, their results apart from those of the ready-made meshes;
    a memory limit decides on the size of the cells."""
    s = spec.load("wing")
    body = sweep._body(s, spec.load_mesh("wing"))
    g = grid.preset("medium", body)
    assert g.surface == pytest.approx(g.base / 16) and len(g.shells) == 3
    size = {z["name"]: z["size"] for z in grid.zones(g, body)}
    assert size["Trailing edges"] == pytest.approx(g.surface / 8, rel=0.01)
    assert size["Global mesh"] == g.base
    cells = lambda q: grid.guess(q, body)["whole"]
    own = g.model_copy(update={"base": g.base / 2})
    assert cells(own) > 2 * cells(g)
    assert grid.label("medium", g) == "medium" and grid.label("own", own).startswith("own_")
    assert grid.digest(own) != grid.digest(g)
    for limit in (0.6, 3.0):
        fit = grid.resolve(g.model_copy(update={"memory": limit}), body)
        assert grid.GB_PER_MILLION * cells(fit) / 1e6 == pytest.approx(0.87 * limit, rel=0.05)
        # the same cells asked for directly are the same mesh
        assert grid.digest(fit) == grid.digest(fit.model_copy(update={"memory": None}))
    before = sweep.preview("wing", False, "medium")["grid"]
    try:
        spec.save(s.model_copy(update={"grid": g.model_copy(update={"memory": 3.0})}))
        out = sweep.preview("wing", False, "own")
        assert out["done"] == 0 and out["grid"]["memory"] == pytest.approx(0.87 * 3.0, rel=0.05)
        assert out["grid"]["settings"]["base"] == fit.base
        assert sweep.preview("wing", False, "medium")["grid"] == before
        picture = grid.head_of(_written(sweep.sketch("wing", "own")))
        assert picture["base"] == fit.base and "found.front0" in picture["arrays"]
    finally:
        spec.save(s)


def _written(data: bytes):
    path = spec.root() / "sketch.bin"
    path.write_bytes(data)
    return path


def test_cutting_a_mesh(tmp_path):
    """Two cubes side by side, written as OpenFOAM writes them, and cut across and along."""
    p = np.array([[x, y, z] for x in (0, 1, 2) for y in (0, 1) for z in (0, 1)], float)
    at = lambda x, y, z: 4 * x + 2 * y + z
    faces = [[at(x, 0, 0), at(x, 1, 0), at(x, 1, 1), at(x, 0, 1)] for x in (1, 0, 2)]
    owner = [0, 0, 1]
    for x in (0, 1):
        for w in (0, 1):
            faces.append([at(x, w, 0), at(x + 1, w, 0), at(x + 1, w, 1), at(x, w, 1)])
            faces.append([at(x, 0, w), at(x + 1, 0, w), at(x + 1, 1, w), at(x, 1, w)])
            owner += [x, x]
    where = tmp_path / "constant/polyMesh"
    where.mkdir(parents=True)

    def put(name, *lists):
        out = b"FoamFile { format binary; }\n// * * * //\n"
        for a in lists:
            out += b"\n%d\n(" % len(a) + a.tobytes() + b")\n"
        (where / name).write_bytes(out)

    put("points", p * grid.TURN)
    put("faces", np.arange(0, 4 * len(faces) + 1, 4, "<i4"), np.array(faces, "<i4").ravel())
    put("owner", np.array(owner, "<i4"))
    put("cellLevel", np.array([3, 4], "<i4"))
    (where / "boundary").write_text(
        "2\n(\n body\n { type wall; inGroups List<word> 1(wall); nFaces 10; startFace 1; }\n)\n"
    )
    mesh = grid.parts(tmp_path)
    cut = grid.planes(mesh, {"x": 0.5, "z": 0.25}, False)
    line = cut["x.pos"]  # a square of the first cube
    assert line.shape == (4, 2, 3) and set(cut["x.level"]) == {3}
    np.testing.assert_allclose(line[:, :, 0], 0.5)
    assert np.linalg.norm(line[:, 0] - line[:, 1], axis=1).sum() == pytest.approx(4)
    assert len(cut["z.pos"]) == 7  # two squares that share a side
    skin = grid.skin(mesh)
    assert len(skin["skin.pos"]) == 12 and len(skin["skin.tri"]) == 20
    assert len(skin["skin.edge"]) == 20
    data = grid.pack({"half": False}, cut | skin)
    (tmp_path / "x.bin").write_bytes(data)
    assert grid.head_of(tmp_path / "x.bin")["arrays"]["x.level"][2] == 4
    with pytest.raises(ValueError, match="deleted"):
        grid.parts(tmp_path / "nothing")


def test_errors_left(tmp_path):
    """The solver's log is read while it grows, also when a line is half written."""
    log = tmp_path / "log.run"
    r = openfoam.Residuals(log)
    assert r.read()["pressure"] == []
    a = "smoothSolver:  Solving for Ux, Initial residual = 0.5, Final residual = 0.1, No Iter 2\n"
    b = "GAMG:  Solving for p, Initial residual = 1e-3, Final residual = 1e-5, No Iterations 2\n"
    log.write_text(a + b[:40])
    assert r.read() == {"speed": [0.5], "pressure": [], "k": [], "omega": []}
    log.write_text(a + b)
    assert r.read()["pressure"] == [1e-3]


def test_runaway_turbulence(tmp_path):
    """Lift and drag looked plausible while omega had fallen to nothing: such a point is refused."""
    solver, flow = openfoam.OpenFoam("coarse", 1), Flow(12, 4)
    omega = openfoam._turbulence(12)[1]
    head = b"FoamFile { format binary; }\ninternalField   nonuniform List<scalar> \n%d\n("
    for low, fine in ((omega / 5, True), (1e-9, False), (np.nan, False)):
        x = np.array([3e5, omega, low, 2e4])
        (tmp_path / "80").mkdir(exist_ok=True)
        (tmp_path / "80/omega").write_bytes(head % len(x) + x.astype("<f8").tobytes() + b")\n;")
        np.testing.assert_array_equal(openfoam._numbers(tmp_path / "80/omega"), x)
        with contextlib.nullcontext() if fine else pytest.raises(SolverError, match="turbulence"):
            solver._check_turbulence(tmp_path, flow)


def test_missing_openfoam(monkeypatch):
    monkeypatch.setattr(openfoam, "find", lambda: None)
    openfoam.environment.cache_clear()
    with pytest.raises(SolverError, match="isn't installed"):
        openfoam.environment()


@pytest.mark.skipif(openfoam.find() is None, reason="OpenFOAM is not installed")
def test_openfoam_on_a_block(tmp_path, monkeypatch):
    """A block in the wind: drag about right, lift with the right sign, second point continues."""
    monkeypatch.setattr(openfoam, "NEXT", 60)
    tri = _box([0.3, 0.4, 0.05])
    mesh = spec.Grid(base=150, steps=2, front=[], rear=[], trailing=0, ahead=6, behind=8,
                     beside=6, above=6, below=6, iterations=150)  # fmt: skip
    shape = Shape("block", tri, True, 0.12, 0.4, 0.3, (-0.075, 0, 0))
    solver, folder, said = openfoam.OpenFoam(mesh, 2), tmp_path / "block", []
    seen = []

    left = {}

    def say(share, text, history=None, picture=None, residuals=None):
        said.append(text)
        left.update(residuals or {})
        seen.append(picture)

    facts = solver.prepare(shape, folder, say)
    assert facts["cells"] > 1000 and solver.prepare(shape, folder, say) == facts
    assert facts["parts"] == 2
    r0 = solver.run(shape, folder, Flow(15, 0), say)
    k0 = coefficients(r0, shape, Flow(15, 0))
    # The picture: full stop in the middle of the front face, less pressure behind.
    live, skin = [x for x in seen if x], r0.picture.skin
    assert live and live[0].iteration < r0.picture.iteration <= 150
    assert len(left["pressure"]) > 100 and left["pressure"][-1] < 0.1 * left["pressure"][0]
    assert left["omega"][-1] != left["omega"][-10]  # still being solved, not frozen
    low, high, mean = r0.notes["yplus"]
    assert 0 <= low < mean < high
    # The mesh for looking at: cut lengthwise, the lines stay in their plane and around the block.
    drawn = grid.planes(grid.parts(folder), {"y": 0.1}, True)
    assert len(drawn["y.pos"]) > 100 and np.allclose(drawn["y.pos"][:, :, 1], 0.1)
    assert grid.report(folder)["cells"] == facts["cells"]
    front = skin.pos[:, 0] > -1e-3
    assert 0.8 < skin.cp[front].max() < 1.3 and skin.cp[skin.pos[:, 0] < -0.299].max() < 0.1
    assert len(r0.picture.cuts) == 4 and 0.9 < max(c.speed.max() for c in r0.picture.cuts) < 2
    assert len(r0.picture.lines) > 10
    k8 = coefficients(solver.run(shape, folder, Flow(15, 8), say), shape, Flow(15, 8))
    assert 0.08 < k0[0] < 0.35 and abs(k0[2]) < 0.06  # drag of a blunt plate, no lift
    # The block is barely thicker than a cell, so only sign and trend mean something. How good the
    # numbers are on a proper mesh is in docs/concepts/wind-tunnel.md, section 7.
    assert k8[2] > k0[2] + 0.05 and k8[0] > k0[0]
    assert any("iterations" in x for x in said)
    assert all(p.poll() is not None for p in solver.running)
    json.dumps([k0, k8])
    # another shape in the same folder gets its own mesh
    wider = dataclasses.replace(shape, triangles=tri * [1, 1.5, 1])
    assert solver.prepare(wider, folder, say)["cells"] != facts["cells"]
    assert solver._latest(folder) == 0
    # The flow of a point is kept under a name and started from again, at another speed.
    facts = solver.prepare(shape, folder, say)
    a = solver.run(shape, folder, Flow(15, 0), say)
    solver.keep(folder, "a", {"a"})
    assert solver.kept(folder) == {"a"}
    fast = solver.run(shape, folder, Flow(30, 0), say, Start(folder, "a", Flow(15, 0), True))
    assert "again" not in fast.notes  # the start was accepted
    # It goes on where the other one ended; from rest, the first drag would be next to nothing.
    h = openfoam._history(folder / "postProcessing/forces/0/forces.dat", shape)
    drag = lift_and_drag(h, shape, Flow(30, 0))[1]
    assert drag[0] == pytest.approx(coefficients(a, shape, Flow(15, 0))[0], rel=0.05)
    assert np.abs(drag / drag[0] - 1).max() < 0.15
    assert solver.kept(folder) == {"a"}
    solver.keep(folder, None, set())
    assert not solver.kept(folder)
