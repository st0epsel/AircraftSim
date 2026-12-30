"""The editor's server routes: import a model, edit, estimate, fly; limits and rights."""

import json
import struct
import time

import numpy as np
import pytest
from starlette.testclient import TestClient

from aircraftsim.app.live import LiveSession
from aircraftsim.hangar import parts, spec
from aircraftsim.viz import hangar_api
from aircraftsim.viz.hangar_api import _job_args
from aircraftsim.viz.server import create_app

from . import hangar_models as models

H = {"X-AircraftSim": "1"}


@pytest.fixture
def hangar(tmp_path):
    old = spec.root()
    spec.set_root(tmp_path / "hangar")
    yield spec.root()
    spec.set_root(old)


@pytest.fixture
def client(hangar, tmp_path):
    session = LiveSession(log_dir=tmp_path / "logs", record=False)
    c = TestClient(create_app(session, tmp_path / "logs"), headers=H)
    c.session = session
    return c


def upload(client, name):
    files = []
    for f, data in models.wing_files():
        r = client.put(f"/api/hangar/{name}/files/{f}", content=data)
        assert r.status_code == 200, r.text
        files.append(r.json()["file"])
    axes = client.post(f"/api/hangar/{name}/suggest", json={"files": files}).json()
    assert axes == {"unit": "mm", "forward": "+z", "up": "+y"}
    return client.post(f"/api/hangar/{name}/import", json={"files": files, **axes}).json()


def test_from_files_to_a_finished_aircraft(client):
    pytest.importorskip("aerosandbox")
    s = client.post("/api/hangar", json={"title": "My Wing!"}).json()
    name = s["name"]
    assert name == "my_wing" and not s["report"]["ready"]
    s = upload(client, name)
    roles = {b["name"]: b["role"] for b in s["spec"]["bodies"]}
    assert roles["wing"] == "wing" and roles["elevon left"] == "surface"
    assert all(b["closed"] for b in s["bodies"])
    # both elevons are set up: stick right moves them against each other, stick back together
    left, right = (s["moves"][x["id"]] for x in s["spec"]["surfaces"])
    assert left[0] == -right[0] != 0 and left[1] == right[1] < 0

    data = client.get(f"/api/hangar/{name}/mesh").content
    n = struct.unpack("<I", data[:4])[0]
    info = json.loads(data[4 : 4 + n])
    xyz = np.frombuffer(data[4 + n :], "<f4").reshape(-1, 6)
    assert len(xyz) == 3 * info["start"][-1] and len(info["names"]) == len(s["bodies"])
    np.testing.assert_allclose(np.linalg.norm(xyz[:, 3:], axis=1), 1, atol=1e-5)

    ready = models.wing()[0]
    doc = s["spec"] | {"parts": [p.model_dump() for p in ready.parts]}
    mass = {b.name: b.mass for b in ready.bodies}
    doc["bodies"] = [b | {"mass": mass[b["name"]]} for b in doc["bodies"]]
    s = client.put(f"/api/hangar/{name}", json=doc).json()
    assert s["report"]["problems"] == ["Compute the aerodynamics (step 5)."]
    assert client.post(f"/api/hangar/{name}/job", json={"kind": "estimate"}).json()["running"]
    assert client.post(f"/api/hangar/{name}/job", json={"kind": "estimate"}).status_code == 422
    for _ in range(600):
        job = client.get(f"/api/hangar/{name}/job").json()
        if not job["running"]:
            break
        time.sleep(0.1)
    assert job["error"] is None and job["progress"] == 1.0, job
    s = client.get(f"/api/hangar/{name}").json()
    assert s["report"]["ready"] and len(s["curves"]["estimate"]["CL"]) > 10
    listed = client.get("/api/hangar").json()["aircraft"]
    assert {a["name"]: a["ready"] for a in listed} == dict.fromkeys(spec.names(), True)
    assert name in spec.names()
    with client.websocket_connect("/ws/live") as ws:
        mine = [v for v in ws.receive_json()["vehicles"] if v["name"] == name]
    assert [v["name"] for v in mine] == [name] and mine[0]["visual"]["type"] == "mesh"

    # importing again keeps what was entered
    s = upload(client, name)
    assert {b["name"]: b["mass"] for b in s["spec"]["bodies"]} == mass
    assert len(s["spec"]["surfaces"]) == 2


def test_renamed_bodies_and_materials(client):
    name = client.post("/api/hangar", json={"title": "Material"}).json()["name"]
    doc = upload(client, name)["spec"]
    i = next(i for i, b in enumerate(doc["bodies"]) if b["name"] == "wing")
    doc["bodies"][i] |= {"name": "Main wing", "material": "EPP foam", "density": 30.0,
                         "computed": True}  # fmt: skip
    s = client.put(f"/api/hangar/{name}", json=doc).json()
    body = s["spec"]["bodies"][i]
    assert body["mass"] == pytest.approx(30 * s["bodies"][i]["volume"], rel=1e-3)
    lights = [p for p in s["spec"]["parts"] if p["kind"] == "light"]
    assert s["report"]["mass"] == pytest.approx(body["mass"] + 0.002, rel=1e-3)
    assert [p["pos"] for p in lights] == s["tips"] and lights[0]["pos"][1] < 0 < lights[1]["pos"][1]
    # The same model in another unit: the body is recognised by its name in the file, and the
    # weight follows the new size.
    source = {**doc["source"], "unit": "cm"}
    s = client.post(f"/api/hangar/{name}/import", json=source).json()
    again = s["spec"]["bodies"][i]
    assert again["name"] == "Main wing" and again["material"] == "EPP foam"
    assert again["mass"] == pytest.approx(1000 * body["mass"], rel=1e-3)
    assert [p["pos"] for p in s["spec"]["parts"] if p["kind"] == "light"] == s["tips"]
    doc = s["spec"]
    doc["bodies"][i]["density"] = None
    r = client.put(f"/api/hangar/{name}", json=doc)
    assert r.status_code == 422 and "choose a material" in r.text


def test_copy_delete_and_a_quad(client, hangar):
    s = client.post("/api/hangar", json={"title": "Quad", "start": "quad"}).json()
    assert s["report"]["ready"] and s["report"]["mass"] == pytest.approx(0.6, abs=1e-3)
    new = client.post("/api/hangar/quad/duplicate", json={"title": "Quad"}).json()["name"]
    assert new == "quad_2"
    assert client.delete("/api/hangar/quad").status_code == 200
    assert client.get("/api/hangar/quad").status_code == 404
    assert [p.name for p in hangar.iterdir()] == ["quad_2"]


def test_an_own_aircraft_can_not_replace_a_built_in_one(client):
    assert client.post("/api/hangar", json={"title": "Aerosonde"}).json()["name"] == "aerosonde_2"


def test_all_aircraft_are_in_one_list_and_can_be_changed(client, hangar):
    listed = {a["name"]: a for a in client.get("/api/hangar").json()["aircraft"]}
    assert set(listed) == set(spec.shipped_names()) and "c172p" in listed and "quad_x250" in listed
    assert all(a["ready"] and a["shipped"] and not a["changed"] for a in listed.values())
    # JSBSim itself is another program, not an aircraft that could be edited.
    flown = {v["name"] for v in client.session.hello()["vehicles"]}
    assert flown - set(listed) == {"jsbsim_c172p"}

    s = client.get("/api/hangar/c172p").json()
    assert s["editable"] and s["shipped"] and not s["changed"]
    assert client.put("/api/hangar/c172p", json=s["spec"]).status_code == 200
    assert not hangar.exists() or not spec.in_hangar("c172p")  # nothing was changed
    assert client.delete("/api/hangar/c172p").status_code == 403
    before = (spec.SHIPPED / "c172p/aircraft.json").read_bytes()
    doc = s["spec"] | {"title": "My Cessna"}
    assert client.put("/api/hangar/c172p", json=doc).json()["report"]["ready"]
    now = {a["name"]: a for a in client.get("/api/hangar").json()["aircraft"]}
    assert len(now) == len(listed) and now["c172p"]["changed"]
    assert now["c172p"]["title"] == "My Cessna"
    assert (spec.SHIPPED / "c172p/aircraft.json").read_bytes() == before
    # Reset: the original is back.
    assert client.delete("/api/hangar/c172p").status_code == 200
    assert client.get("/api/hangar/c172p").json()["spec"]["title"] == s["spec"]["title"]


def test_quads_have_a_model_for_every_step(client):
    new = client.post("/api/hangar/quad_x250/duplicate", json={}).json()["name"]
    made = client.post("/api/hangar", json={"title": "From a quad", "start": "quad"}).json()["name"]
    for name in ("quad_x250", new, made):
        s = client.get(f"/api/hangar/{name}").json()
        assert s["report"]["ready"] and s["mesh"] and s["hovers"] and not s["glides"], name
        assert len(s["spec"]["bodies"]) == 13 and all(b["closed"] for b in s["bodies"])
        assert s["report"]["mass"] == pytest.approx(0.6, abs=2e-3)
    assert s["drag"]["estimate"] != client.get(f"/api/hangar/{new}").json()["drag"]["estimate"]


def test_bad_input_is_refused(client, hangar):
    client.post("/api/hangar", json={"title": "A"})
    put = lambda f, data: client.put(f"/api/hangar/a/files/{f}", content=data)
    assert put("x.stl", b"PK\x03\x04 zip" * 20).status_code == 422
    assert put("x.exe", b"solid").status_code == 422
    good = models.wing_files()[0][1]
    assert put("..%2F..%2Fescape.stl", good).status_code in (200, 404, 405)
    assert not list(hangar.parent.glob("*escape*"))
    r = client.post("/api/hangar/a/import", json={"files": ["../a/aircraft.json"]})
    assert r.status_code == 422
    doc = client.get("/api/hangar/a").json()["spec"]
    r = client.put("/api/hangar/a", json=doc | {"color": "red"})
    assert r.status_code == 422 and "color" in r.json()["detail"]
    assert client.put("/api/hangar/a", json=doc | {"cruise_speed": -3}).status_code == 422
    for bad in ("..", "A", "nothing", "a%2F.."):
        assert client.get(f"/api/hangar/{bad}").status_code == 404
        assert client.delete(f"/api/hangar/{bad}").status_code in (404, 405)
    assert client.post("/api/hangar/a/job", json={"kind": "rm"}).status_code == 422


def test_who_may_change(client, hangar, tmp_path):
    client.post("/api/hangar", json={"title": "A"})
    other_site = TestClient(client.app)
    assert other_site.delete("/api/hangar/a").status_code == 403
    viewer = TestClient(create_app(None, tmp_path / "logs"), headers=H)
    assert viewer.get("/api/hangar").json()["editable"] is False
    assert viewer.get("/api/hangar/a").status_code == 200
    assert viewer.delete("/api/hangar/a").status_code == 403
    assert viewer.post("/api/hangar", json={"title": "B"}).status_code == 403
    assert viewer.get("/api/controllers").json()["editable"] is False
    assert viewer.post("/api/controllers", json={"title": "B"}).status_code == 403
    assert viewer.put("/api/setups/a/stabilised", json={}).status_code == 403


def test_a_damaged_file_does_not_stop_the_others(client, hangar):
    client.post("/api/hangar", json={"title": "Quad", "start": "quad"})
    (hangar / "broken").mkdir()
    (hangar / "broken" / "aircraft.json").write_text('{"format": 1')
    a = {x["name"]: x for x in client.get("/api/hangar").json()["aircraft"]}
    assert a["broken"]["damaged"] and a["quad"]["ready"]
    with client.websocket_connect("/ws/live") as ws:
        assert "quad" in [v["name"] for v in ws.receive_json()["vehicles"]]


def test_looking_inside_the_wind_tunnel(client, hangar):
    """Only the solver's own text files can be read, and only known options reach the worker."""
    client.post("/api/hangar", json={"title": "A"})
    case = hangar / "a/cfd/half"
    for name, text in (("system/controlDict", "endTime 7;"), ("log.run", "x" * 200_000 + "end"),
                       ("constant/polyMesh/points", "large"), ("shape.txt", "key")):  # fmt: skip
        (case / name).parent.mkdir(parents=True, exist_ok=True)
        (case / name).write_text(text)
    (case / "system/elsewhere").symlink_to(hangar / "a/aircraft.json")
    found = client.get("/api/hangar/a/case").json()
    assert [f["name"] for f in found["files"]] == ["half/log.run", "half/system/controlDict"]
    assert client.get("/api/hangar/a/case/half/system/controlDict").json()["text"] == "endTime 7;"
    log = client.get("/api/hangar/a/case/half/log.run").json()
    assert log["cut"] and log["text"].endswith("end") and len(log["text"]) == 150_000
    for bad in ("half/system/elsewhere", "half/shape.txt", "..%2F..%2Faircraft.json", "nothing"):
        assert client.get(f"/api/hangar/a/case/{bad}").status_code == 404, bad
    for bad in ("grid_medium_half/x", "live/x", "..%2Fsweep/x"):
        assert client.get(f"/api/hangar/a/plane/{bad}?at=0").status_code == 404, bad
    args = _job_args({"mesh": "own", "only_mesh": True, "test": {"deflect": {"s1": 5}}, "x": 1})
    assert args[:3] == ["--mesh", "own", "--mesh-only"] and args[-1] == "s1=5"
    assert _job_args({"mesh": "own; rm"}) == []


def test_propellers(client, monkeypatch):
    assert len(client.get("/api/parts").json()["propellers"]) == 4
    text = "J CT CP eta\n0.1 0.10 0.05 0.2\n0.4 0.07 0.045 0.6\n0.7 0.02 0.03 0.5\n"
    r = client.post(
        "/api/parts/propeller",
        json={"name": "Mine", "diameter": 0.2, "pitch": 0.1, "text": text},
    )
    assert r.status_code == 200 and len(client.get("/api/parts").json()["propellers"]) == 5

    r = client.post("/api/parts/ballast", json={"name": "Glue", "mass": 0.004, "keep": True})
    assert r.status_code == 200 and r.json()["kind"] == "ballast"
    assert "Glue" in [e["name"] for e in client.get("/api/parts").json()["other"]]
    assert client.post("/api/parts/ballast", json={"name": "x", "mass": 0}).status_code >= 400

    def offline(url):
        raise OSError("no route to host")

    monkeypatch.setattr(parts.uiuc_index, "__defaults__", (offline,))
    r = client.get("/api/parts/uiuc")
    assert r.status_code == 503 and "propeller database" in r.json()["detail"]


def test_battery_in_the_frame_and_endless_mode(client, hangar):
    client.post("/api/hangar", json={"title": "Quad", "start": "quad"})
    session = LiveSession(record=False)
    session.select("quad")
    src = session.source
    full = src.reset("air")["extra"]
    assert full["battery"][0] == pytest.approx(1.0) and not full["endless"]
    from aircraftsim.viz.protocol import ControlFrame

    c = ControlFrame(sticks=[0, 0, 0, 0.5], mode=1)
    used = [src.step(c, 1 / 60)["extra"]["battery"] for _ in range(120)][-1]
    assert used[0] < 0.999 and used[1] < full["battery"][1] and used[2] > 5
    compiled = src._step._cache_size()
    session.handle({"type": "battery", "endless": True})
    after = [src.step(c, 1 / 60)["extra"] for _ in range(60)][-1]
    assert after["battery"][0] == pytest.approx(used[0], abs=2e-4) and after["endless"]
    assert after["battery"][1] < 16.8  # the voltage still sags
    assert src._step._cache_size() == compiled  # nothing was compiled again
    # an edited aircraft is built again when it is selected, an unchanged one isn't
    session.select("quad")
    assert session.source is src
    s = spec.load("quad")
    s.parts[-1].mass += 0.1
    spec.save(s)
    session.select("quad")
    assert session.source is not src and float(session.source.vehicle.mass) > 0.69
    # deleted while it is loaded: the menus still know it, and it doesn't come back
    client.delete("/api/hangar/quad")
    hello = session.hello()
    assert "quad" in [v["name"] for v in hello["vehicles"]] and "quad" not in spec.names()
    session.handle({"type": "vehicle", "name": "quad"})
    for _ in range(500):
        if failed := next((m for m in session.tick() if m.get("failed")), None):
            break
        time.sleep(0.01)
    assert failed["failed"] == "quad" and failed["current"] == "quad"


def test_controller_routes(client):
    a = client.get("/api/controllers").json()
    assert [d["name"] for d in a["controllers"]] == [
        "quad_x250",
        "quad_x250_acro",
        "quad_x250_angle",
    ]
    assert a["controllers"][1]["used_by"] and not a["controllers"][0]["used_by"]
    d = client.post("/api/controllers", json={"title": "Mine", "from": "quad_x250"}).json()
    assert d["name"] == "mine" and d["p"] == [18, 18, 12]
    assert client.post("/api/controllers", json={"title": "Mine"}).json()["title"] == "Mine 2"

    r = client.post("/api/controllers/analyse", json={"design": d, "aircraft": "quad_x250"}).json()
    assert r["loops"]["roll"]["phase"] == pytest.approx(60, abs=1) and not r["warnings"]
    json.dumps(r, allow_nan=False)
    q = {"design": d, "aircraft": "quad_x250", "quickness": 1}
    new = client.post("/api/controllers/suggest", json=q).json()
    assert new["p"][0] > 30 and new["name"] == "mine"
    assert client.get("/api/controllers/mine").json()["p"] == [18, 18, 12]  # only suggested
    assert client.put("/api/controllers/mine", json=new).json()["p"] == new["p"]

    for bad in (d | {"p": [-1, 0, 0]}, d | {"extra": 1}):
        assert client.put("/api/controllers/mine", json=bad).status_code == 422
    assert client.put("/api/controllers/quad_x250", json=d).status_code == 422
    assert client.put("/api/controllers/other", json=d).status_code == 404
    wrong = {"design": d, "aircraft": "aerosonde"}
    assert client.post("/api/controllers/analyse", json=wrong).status_code == 422

    use = "/api/setups/quad_x250/stabilised"
    assert client.put(use, json={"controller": "mine"}).status_code == 200
    a = client.get("/api/controllers").json()
    assert next(x for x in a["controllers"] if x["name"] == "mine")["used_by"]
    assert "still used" in client.delete("/api/controllers/mine").json()["detail"]
    client.put(use, json={"controller": ""})
    assert client.delete("/api/controllers/mine").status_code == 200
    assert client.get("/api/controllers/mine").status_code == 404


def test_saving_a_design_reaches_the_flying_quad(client, hangar):
    session = client.session
    session.select("quad_x250", "air")
    client.post("/api/controllers", json={"title": "Mine"})
    client.put("/api/setups/quad_x250/stabilised", json={"controller": "mine"})
    d = client.get("/api/controllers/mine").json()
    client.put("/api/controllers/mine", json=d | {"rate_max": [300, 300, 300], "mode": "acro"})
    src = session.source
    assert np.degrees(float(src.tune[0].hover.rate_max[0])) == pytest.approx(300)
    assert float(src.tune[0].lock) == 0.0
    # The designer changes the values of one setup, and stores what differs.
    d = client.get("/api/controllers/mine").json() | {"p": [21, 21, 12]}
    page = client.put("/api/setups/quad_x250/stabilised/design", json={"design": d}).json()
    assert page["setups"][0]["values"] == {"p_roll": 21, "p_pitch": 21}
    assert client.get("/api/controllers/mine").json()["p"] == [18, 18, 12]


def test_an_arm_of_a_quad_becomes_a_wing_and_back(client):
    """Only the drag of a quad is known: that must not be taken for the tables of a wing."""
    at = "/api/hangar/quad_x250_angle"
    doc = client.get(at).json()["spec"]
    arms = [b for b in doc["bodies"] if b["name"].startswith("Arm")]
    assert len(arms) == 4
    for b in arms:
        b["role"] = "wing"
    r = client.put(at, json=doc)
    assert r.status_code == 200, r.text
    problems = r.json()["report"]["problems"]
    assert len(problems) == 1 and "The wind tunnel doesn't need one" in problems[0]
    assert client.get(at).status_code == 200
    listed = {a["name"]: a for a in client.get("/api/hangar").json()["aircraft"]}
    assert not listed["quad_x250_angle"]["ready"] and listed["quad_x250"]["ready"]
    for b in arms:
        b["role"] = "other"
    assert client.put(at, json=doc).json()["report"]["ready"]


def test_a_winged_quad_without_its_wing(client):
    """The other way round: tables of a wing are left over."""
    at = "/api/hangar/winged_quad"
    doc = client.get(at).json()["spec"]
    for b in doc["bodies"]:
        if b["role"] in ("wing", "tail", "fin"):
            b["role"] = "other"
    r = client.put(at, json=doc)
    assert r.status_code == 200, r.text
    assert not r.json()["glides"] and client.get("/api/hangar").status_code == 200


def test_a_fault_in_one_aircraft_leaves_the_others(client, monkeypatch):
    real = hangar_api.build.report

    def broken(spec, mesh):
        if spec.name == "broken":
            raise KeyError("reference")
        return real(spec, mesh)

    monkeypatch.setattr(hangar_api.build, "report", broken)
    client.post("/api/hangar", json={"title": "Broken"})
    listed = {a["name"]: a for a in client.get("/api/hangar").json()["aircraft"]}
    assert (
        "Fault in the program" in listed["broken"]["problems"][0] and listed["quad_x250"]["ready"]
    )
    doc = {"title": "Broken"}
    r = client.put("/api/hangar/broken", json=doc)
    assert r.status_code == 500 and "fault in the program" in r.json()["detail"]
