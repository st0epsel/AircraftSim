"""Control setups (docs/concepts/control-setups.md): storing, converting old files, the table,
values, and changing them in flight."""

import json

import numpy as np
import pytest
from starlette.testclient import TestClient

from aircraftsim.aircraft import lookup
from aircraftsim.app.live import LiveSession
from aircraftsim.control import program
from aircraftsim.hangar import setups, spec
from aircraftsim.sources.fdm_source import FDMSource
from aircraftsim.viz.hangar_api import RESERVED
from aircraftsim.viz.protocol import ControlFrame
from aircraftsim.viz.server import create_app


@pytest.fixture(autouse=True)
def folders(tmp_path):
    before = spec.root(), program.root()
    spec.set_root(tmp_path / "hangar")
    program.set_root(tmp_path / "controllers")
    yield tmp_path
    spec.set_root(before[0])
    program.set_root(before[1])


def own(name):
    return spec.duplicate(name, f"My {name}", RESERVED).name


def test_what_an_aircraft_starts_with():
    kinds = lambda n: [s.kind for s in setups.of(n).setups]
    assert kinds("ultra_stick") == ["stabilised", "direct"]
    assert kinds("quad_x250") == kinds("tiltrotor") == ["stabilised"]


def test_older_files_are_converted(folders):
    """Format 3 kept gains in the aircraft and the code in controllers/settings.json."""
    name = own("ultra_stick")
    path = spec.folder(name) / "aircraft.json"
    doc = json.loads(path.read_text())
    for k in ("setups", "setup", "flight_direction"):
        doc.pop(k, None)
    doc |= {"format": 3, "kind": "fixed_wing"}
    path.write_text(json.dumps(doc))
    program.root().mkdir()
    old = {name: {"file": "example/wing_hold.cpp", "params": {"example/wing_hold.cpp": {"kp": 2}}}}
    (program.root() / "settings.json").write_text(json.dumps(old))
    book = setups.of(name)
    assert [s.kind for s in book.setups] == ["stabilised", "direct", "code"]
    assert book.first.controller == "example/wing_hold.cpp" and book.first.values == {"kp": 2}
    assert json.loads(path.read_text())["format"] == 3  # reading alone changes nothing
    setups.save(name, book)
    now = json.loads(path.read_text())
    assert now["format"] == 5 and now["setup"] == book.first.id


def test_copies_take_their_setups_along():
    book = setups.of("ultra_stick")
    book.setups[0].title, book.default = "Calm", "direct"
    setups.save("ultra_stick", book)
    again = setups.of(own("ultra_stick"))
    assert again.setups[0].title == "Calm" and again.first.kind == "direct"


def test_the_table_of_a_direct_setup():
    """Only changed cells are stored; every other one follows the control surfaces."""
    name = own("ultra_stick")
    entry = lookup(name)
    base, names = entry.extra["base"], entry.extra["outputs"]
    ident = [o["id"] for o in names if o["kind"] == "surface"][0]
    row = [o["id"] for o in names].index(ident)
    direct = setups.Setup(id="d", title="D", kind="direct", table={ident: {"aux1": 5.0}})
    book = setups.Book([direct], "d")
    law = setups.law(book, direct, base, names)
    col = setups.FUNCTIONS.index("aux1")
    assert float(law.mix[row, col]) == pytest.approx(np.radians(5))
    rest = np.array(law.mix - base.law.mix)
    rest[row, col] = 0
    np.testing.assert_allclose(rest, 0, atol=1e-7)
    assert float(law.direct) == 1


def test_changing_in_flight_needs_no_compiling():
    name = own("tiltrotor")
    book = setups.of(name)
    book.setups += [
        setups.Setup(id="direct", title="Direct", kind="direct"),
        setups.Setup(
            id="soft",
            title="Soft",
            kind="stabilised",
            values={"rate_max_roll": 120.0, "rate_center_roll": 60.0},
        ),
    ]
    setups.save(name, book)
    src = FDMSource(lookup(name))
    src.set_book(book)
    src.reset("air")
    hold = ControlFrame(sticks=[0, 0, 0, float(src.vehicle.hover_throttle())], mode=1,
                        aux=[0, 0, 1, 0])  # fmt: skip
    for _ in range(10):
        src.step(hold, 1 / 60)
    compiled = src._step._cache_size()
    before = src.state.rb
    src.fly_setup("soft")
    np.testing.assert_array_equal(src.state.rb.pos, before.pos)
    roll = hold.model_copy(update={"sticks": [1.0, *hold.sticks[1:]], "mode": 0})
    for _ in range(40):
        f = src.step(roll, 1 / 60)
    assert f["setup"] == "soft" and np.degrees(f["omega"][0]) == pytest.approx(120, rel=0.25)
    src.fly_setup("direct")
    f = src.step(roll, 1 / 60)
    assert f["setup"] == "direct" and src._step._cache_size() == compiled


def test_every_setup_through_the_viewer(folders):
    name = own("winged_quad")
    s = LiveSession(name, log_dir=folders / "logs", record=False)
    s.select(name)
    c = TestClient(create_app(s, folders / "logs"), headers={"X-AircraftSim": "1"})
    at = f"/api/setups/{name}"
    try:
        page = c.get(at).json()
        assert page["hovers"] and page["glides"] and page["flies"] == page["default"]
        kinds = [o["kind"] for o in page["outputs"]]
        assert kinds == sorted(kinds, key=("surface", "tilt", "motor").index)
        assert {x["name"] for x in page["channels"]} >= {"rc", "imu", "attitude"}
        page = c.post(at, json={"title": "Sticks", "kind": "direct"}).json()
        new, motor = page["new"], page["outputs"][-1]["id"]
        change = {
            "table": {motor: {"aux2": 0.5}},
            "channels": {"aux2": {"axis": 6, "invert": True}},
            "names": {"aux2": "Gear"},
        }
        r = c.put(f"{at}/{new}", json=change)
        assert r.status_code == 200, r.text
        saved = next(x for x in spec.load(name).setups if x.id == new)
        assert saved.table == {motor: {"aux2": 0.5}} and saved.names == {"aux2": "Gear"}
        assert c.put(f"{at}/{new}", json={"table": {motor: {"roll": 1e9}}}).status_code == 422
        copy = c.post(at, json={"from": new}).json()
        assert copy["new"] != new and len(copy["setups"]) == 3
        r = c.post(f"{at}/stabilised/value", json={"name": "p_roll", "value": 11})
        assert r.status_code == 200, r.text
        assert float(s.source.tune[0].hover.kp[0]) == pytest.approx(11)
        assert c.get("/api/setups/no_such_aircraft").status_code == 404
    finally:
        s.close()
