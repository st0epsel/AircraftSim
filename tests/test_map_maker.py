"""The map maker: gates written into the file, tilted gates, pictures, and swissloader's work,
with a stand-in for swissloader."""

import json
import math
import os
import sys
import textwrap
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from aircraftsim.sim import landscapes, maps
from aircraftsim.sim.gates import Gate
from aircraftsim.sim.maps import WORLDS
from aircraftsim.sim.race import course_id, course_line
from aircraftsim.sim.surroundings import Surroundings
from aircraftsim.sim.worlds import World
from aircraftsim.viz import swiss

KEY = {"X-AircraftSim": "1"}
TEXT = """{
  "format": 1,
  "title": "gates and title",
  "gates": [
    {"at": [0, 0, 12], "heading": 0, "note": "mine"},
    {"at": [120, 20, 14], "heading": 20}
  ],

  "objects": [
    {"type": "cylinder", "at": {"between": [0, 1], "right": 40}, "radius": 2, "height": 30}
  ]
}
"""


class Session:
    """Stands for the running simulator, which these routes only ask for its presence."""

    def __getattr__(self, name):
        return lambda *a, **k: None


@pytest.fixture
def root(tmp_path, monkeypatch):
    before = maps.root()
    maps.set_root(tmp_path / "maps")
    (tmp_path / "maps").mkdir()
    yield tmp_path / "maps"
    maps.set_root(before)


@pytest.fixture
def web(root):
    from fastapi import FastAPI

    from aircraftsim.viz.maps_api import maps_router

    app = FastAPI()
    app.include_router(maps_router(Session()))
    return TestClient(app, headers=KEY)


# ------------------------------------------------------------------------------ tilted gates
def test_a_tilted_gate_is_passed_along_its_way():
    g = Gate("g", (0.0, 0.0, -50.0), math.radians(90), 8.0, 5.0, tilt=math.radians(30))
    assert np.allclose(g.way, [0, math.cos(math.radians(30)), -0.5])
    c = np.array(g.center)
    assert g.crossing(c - 5 * g.way, c + 5 * g.way)[1] == 1
    for off, inside in ((2.4, True), (2.6, False)):
        p = c + off * g.under
        assert (g.crossing(p - g.way, p + g.way) is not None) == inside
    low = g.bar_boxes()[1]
    assert np.allclose(low.middle - c, (2.5 + g.thickness / 2) * g.under)
    p = low.middle
    assert np.isfinite(low.hits((p - g.way)[None], (p + g.way)[None]))[0]
    assert np.isinf(low.hits((c - g.way)[None], (c + g.way)[None]))[0]


def test_the_course_climbs_through_a_tilted_gate():
    gates = (Gate("start", (0, 0, -20), 0, 8, 5, role="start", tilt=math.radians(25)),
             Gate("finish", (100, 0, -40), 0, 8, 5, role="finish"))  # fmt: skip
    line = course_line(gates, 0.5)
    d = line[1] - line[0]
    assert math.degrees(math.atan2(-d[2], d[0])) == pytest.approx(25, abs=1)
    upright = (Gate("start", (0, 0, -20), 0, 8, 5, role="start"), gates[1])
    assert course_id(gates) != course_id(upright)
    near = Surroundings(World("w", "w", "", gates=gates))
    low = gates[0].bar_boxes()[1].middle
    distance, towards = near.nearest(low + 3 * gates[0].under)
    assert distance == pytest.approx(3 - gates[0].thickness / 2)
    assert np.allclose(towards, -gates[0].under, atol=1e-6)


# ------------------------------------------------------------------------ writing into a file
def test_only_the_changed_values_are_replaced():
    new = [{"at": [1, 2, 9], "heading": 5, "tilt": -10}, {"at": [90, 0, 9], "heading": 0}]
    text = maps.changed(TEXT, {"gates": new, "laps": 0})
    data = json.loads(text)
    assert data["gates"] == new and data["laps"] == 0
    assert data["title"] == "gates and title" and data["objects"] == json.loads(TEXT)["objects"]
    assert TEXT[TEXT.index('  "objects"') :] in text  # the rest stays as it was written
    assert json.loads(maps.changed("{}", {"gates": []})) == {"gates": []}
    assert maps.changed(text, {"gates": new, "laps": 0}) == text


def test_gates_are_saved_undone_and_refused(web, root):
    (root / "a.json").write_text(TEXT)
    page = web.post("/api/maps/a/open").json()
    gates = page["gates"]
    assert gates[0]["note"] == "mine"
    gates[1]["at"] = [130, 30, 20]
    seen = page["revision"]
    after = web.put("/api/maps/a/gates", json={"gates": gates, "laps": 0, "seen": seen}).json()
    assert after["world"]["gates"][1]["center"] == [130, 30, -20] and after["opened"]
    assert "laps" not in json.loads((root / "a.json").read_text())
    kept = (root / "a.json").read_text()
    # Made on an older version; an object needs the second gate; one of them in the ground.
    for body in ({"gates": gates, "seen": seen}, {"gates": []},
                 {"gates": [gates[0], {"at": [130, 30, 1], "heading": 0}]}):  # fmt: skip
        assert web.put("/api/maps/a/gates", json=body).status_code == 422
    assert (root / "a.json").read_text() == kept
    assert web.put("/api/maps/a/gates", json={"gates": gates}, headers={"X-AircraftSim": ""})
    assert TEXT == maps._read(WORLDS.version("a", "opened"))


def test_a_picture_is_kept_until_the_map_changes(web, root):
    (root / "a.json").write_text(TEXT)
    revision = web.get("/api/maps/a").json()["revision"]
    at = "/api/maps/a/picture"
    assert web.get(at).status_code == 404
    jpeg = b"\xff\xd8\xff" + bytes(100)
    assert web.put(at, content=b"<html>", params={"revision": revision}).status_code == 422
    assert web.put(at, content=jpeg, params={"revision": "other"}).status_code == 409
    assert web.put(at, content=jpeg, params={"revision": revision}).status_code == 200
    assert web.get(at).content == jpeg and (root / "a.jpg").is_file()
    assert web.get("/api/maps/a").json()["picture"]
    later = time.time() + 5
    os.utime(root / "a.json", (later, later))
    assert web.get(at).status_code == 404
    WORLDS.remove("a")
    assert not (root / "a.jpg").exists()


# -------------------------------------------------------------------------------- swissloader
LOADER = """
import json, sys, time
from pathlib import Path
ask = json.loads(sys.stdin.readline())
tell = lambda **w: print(json.dumps(w), flush=True)
folder = Path(ask["folder"]); part = folder.with_name(f".{folder.name}.part")
(folder.parent / f"{ask['do']}.ask").write_text(json.dumps(ask)) if folder.parent.exists() else None
if ask["east"] == 2600000: tell(error="no photo there"); sys.exit(1)
part.mkdir(parents=True); tell(share=0.5, text="half")
if ask["do"] == "build" and ask["title"] == "slow": time.sleep(60)
if ask["do"] == "build" and ask["title"] == "broken": raise RuntimeError("out of memory")
about = {"format": FORMAT, "size": ask["size"], "place": {"east": ask["east"],
         "north": ask["north"]}, "preview": ask["do"] == "preview", "n": time.time()}
(part / "landscape.json").write_text(json.dumps(about))
if folder.exists(): import shutil; shutil.rmtree(folder)
part.rename(folder); tell(done=True, format=FORMAT)
"""


@pytest.fixture
def loader(tmp_path, monkeypatch):
    file = tmp_path / "loader.py"
    file.write_text(textwrap.dedent(LOADER).replace("FORMAT", str(landscapes.FORMAT)))
    monkeypatch.setattr(swiss, "loader", lambda: ([sys.executable, str(file)], dict(os.environ)))
    # These landscapes have no terrain; what is solid is tested in test_solid.py.
    monkeypatch.setattr("aircraftsim.sim.worlds.land", lambda name: None)
    monkeypatch.setattr("aircraftsim.viz.maps_api.solid_hints", lambda loaded, land: ())


def _done(web, name):
    for _ in range(200):
        job = web.get(f"/api/maps/{name}").json()["job"]
        if not job["running"]:
            return job
        time.sleep(0.05)
    raise AssertionError("still running")


def _new(web, title, place="2686000, 1157000"):
    return web.post("/api/maps", json={"title": title, "place": place, "size": 3000})


def test_a_swiss_map_from_place_to_build(web, root, loader):
    name = _new(web, "Gotthard pass").json()["name"]
    page = web.post(f"/api/maps/{name}/open").json()
    assert name == "gotthard_pass" and page["landscape"]["preview"]
    assert any("only a preview" in h["text"] for h in page["hints"])
    gates = [{"at": [0, 0, -12], "heading": 0, "tilt": 10}, {"at": [120, 20, 14], "heading": 20}]
    before = web.put(f"/api/maps/{name}/gates", json={"gates": gates}).json()["revision"]
    assert web.post(f"/api/maps/{name}/build").status_code == 200
    assert _done(web, name)["error"] is None
    ask = json.loads((root / "landscapes" / "build.ask").read_text())
    assert ask["gates"] == gates and ask["closed"] is False and ask["size"] == 3000
    page = web.get(f"/api/maps/{name}").json()
    assert not page["landscape"]["preview"] and page["revision"] != before  # it is another world
    web.delete(f"/api/maps/{name}?landscape=1")
    assert not (root / "landscapes" / name).exists() and not (root / f"{name}.json").exists()


@pytest.mark.parametrize("title, says", [("broken", "out of memory"), ("slow", None)])
def test_a_failed_or_cancelled_build_changes_nothing(web, root, loader, title, says):
    name = _new(web, title).json()["name"]
    kept = (root / "landscapes" / name / "landscape.json").read_text()
    web.post(f"/api/maps/{name}/build")
    assert web.post(f"/api/maps/{name}/build").status_code == 422 or title == "broken"
    if title == "slow":
        for _ in range(100):
            if web.get(f"/api/maps/{name}").json()["job"]["text"] == "half":
                break
            time.sleep(0.05)
        job = web.delete(f"/api/maps/{name}/build").json()["job"]
        assert job["cancelled"] and not job["running"] and job["error"] is None
    else:
        assert says in _done(web, name)["error"]
    assert (root / "landscapes" / name / "landscape.json").read_text() == kept
    assert not list((root / "landscapes").glob(".*"))


def test_a_shared_landscape_is_not_built_over(web, root, loader):
    name = _new(web, "one").json()["name"]
    copy = web.post("/api/maps", json={"title": "two", "like": name}).json()["name"]
    kept = (root / "landscapes" / "one" / "landscape.json").read_text()
    web.post(f"/api/maps/{copy}/build")
    assert _done(web, copy)["error"] is None
    assert (root / "landscapes" / "one" / "landscape.json").read_text() == kept
    assert WORLDS[name].landscape == "one" and WORLDS[copy].landscape not in ("one", None)
    web.delete(f"/api/maps/{name}")
    assert (root / "landscapes" / "one").is_dir()  # only if it is asked for


def test_no_map_without_its_preview(web, root, loader):
    answer = _new(web, "nowhere", "2600000, 1200000")
    assert answer.status_code == 422 and "no photo there" in answer.json()["detail"]
    assert not list(root.glob("*.json"))


@pytest.mark.parametrize("text, place", [
    ("2686000, 1157000", (2686000, 1157000)), ("1157000,2686000", (2686000, 1157000)),
    ("686'000, 157'000", (2686000, 1157000)), ("46.951083, 7.438632", (2600000, 1200000)),
])  # fmt: skip
def test_places(text, place):
    assert swiss.place(text) == pytest.approx(place, abs=2)


def test_a_place_needs_two_numbers():
    with pytest.raises(ValueError, match="two numbers"):
        swiss.place("Gotthard")


def test_without_swissloader_the_page_says_so(web, tmp_path, monkeypatch):
    monkeypatch.setenv("SWISSLOADER", str(tmp_path))
    assert "swissloader" in web.get("/api/maps").json()["swiss"]
    assert (
        web.post("/api/maps", json={"place": "2686000, 1157000", "size": 3000}).status_code == 422
    )
