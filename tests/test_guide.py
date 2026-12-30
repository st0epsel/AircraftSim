"""The code in docs/writing-controllers.md works as printed, and the ArduPilot installer."""

import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from aircraftsim.aircraft import REGISTRY
from aircraftsim.control import functions, program
from aircraftsim.control.flying import FlightCode
from aircraftsim.sources.fdm_source import FDMSource
from aircraftsim.viz.protocol import ControlFrame
from aircraftsim.viz.recorder import Recorder

ROOT = Path(__file__).parents[1]
GUIDE = (ROOT / "docs/writing-controllers.md").read_text(encoding="utf-8")
BLOCKS = re.findall(r"^```(python|cpp)\n(.*?)^```", GUIDE, re.M | re.S)
ARDUPILOT = ROOT / "src/aircraftsim/control/cpp/ardupilot/install.py"


@pytest.fixture
def folder(tmp_path):
    before = program.root()
    program.set_root(tmp_path)
    yield tmp_path
    program.set_root(before)


def test_the_guide_has_the_expected_blocks():
    assert [kind for kind, _ in BLOCKS] == ["python", "cpp", *["python"] * 4]


@pytest.mark.parametrize("block, name", [(0, "first.py"), (1, "first.cpp"), (2, "rates.py")])
def test_controllers_of_the_guide_fly(folder, block, name):
    (folder / name).write_text(BLOCKS[block][1])
    src = FDMSource(REGISTRY["quad_x250"])
    src.code = FlightCode(f"own/{name}", {}, src.entry.physics_hz)
    src.code.realtime = False
    assert src.code.error is None, src.code.error
    try:
        src.reset("air")
        for _ in range(30):
            f = src.step(ControlFrame(sticks=[0.25, 0, 0, 0.3]), 1 / 60)
        assert src.code.error is None and src.code.used
        # The JAX one starts with weak gains, which the training improves.
        assert f["omega"][0] == pytest.approx(1.5, abs=0.6 if block == 2 else 0.35)
        assert np.abs(f["omega"][1:]).max() < 0.2
    finally:
        src.code.close()


def test_training_of_the_guide(folder, capsys):
    (folder / "rates.py").write_text(BLOCKS[2][1])
    names = {}
    exec(compile(BLOCKS[3][1], "guide", "exec"), names)
    first, _ = names["batch_cost"](program.load_jax(folder / "rates.py"), names["keys"])
    assert float(names["c"]) < 0.6 * float(first)
    assert "gains" in capsys.readouterr().out


def tree(at: Path):
    """The lines of ArduPilot that the installer looks for."""
    for lib, limit, enum in (
        ("AC_CustomControl", "CUSTOMCONTROL_MAX_TYPES", "CONT_PID"),
        ("AP_CustomControl", "AP_PLANE_CUSTOMCONTROL_MAX_TYPES", "PID"),
    ):
        d = at / "libraries" / lib
        d.mkdir(parents=True)
        (d / f"{lib}.h").write_text(
            f"#define {limit} 2\nenum class CustomControlType : uint8_t {{\n"
            f"        {enum:<16}= 2,\n}};\n"
        )
        (d / f"{lib}.cpp").write_text(
            f'#include "{lib}_PID.h"\n'
            f"const AP_Param::GroupInfo {lib}::var_info[] = {{\n    AP_GROUPEND\n}};\n"
            "    switch (CustomControlType(_controller_type)) {\n"
            "        default:\n            return;\n"
        )


def install(*args):
    cmd = [sys.executable, str(ARDUPILOT), *map(str, args)]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=30)


def test_installer(tmp_path):
    ap, code = tmp_path / "ardupilot", program.EXAMPLES / "quad_net.cpp"
    assert install(ap, code).returncode
    tree(ap)
    files = lambda: {p: p.read_text() for p in ap.rglob("*") if p.is_file()}
    before = files()
    shown = install(ap, code, "--show")
    assert "+#define CUSTOMCONTROL_MAX_TYPES 3" in shown.stdout and files() == before
    assert install(ap, code).returncode == 0
    after = files()
    for lib in ("AC_CustomControl", "AP_CustomControl"):
        d = ap / "libraries" / lib
        assert (d / "flight_code_own.cpp").read_text() == code.read_text()
        assert (d / "quad_net.h").is_file() and (d / "flight_code.h").is_file()
        source = after[d / f"{lib}.cpp"]
        assert source.count("AP_SUBGROUPVARPTR") == source.count("FLIGHT_CODE:") == 1
        assert source.index("FLIGHT_CODE:") < source.index("default:")
        assert "= 3," in after[d / f"{lib}.h"]
    assert install(ap, code).stdout == "" and files() == after  # a second time changes nothing

    # An unknown version of ArduPilot, or a file of another level: nothing is written.
    h = ap / "libraries/AP_CustomControl/AP_CustomControl.h"
    h.write_text("something else\n")
    before = files()
    assert "isn't there" in install(ap, code).stderr and files() == before
    sticks = tmp_path / "x.cpp"
    sticks.write_text("FLIGHT_CODE(X, STICKS, 50)\n")
    assert "TORQUE" in install(ap, sticks).stderr


def test_functions_of_the_guide_are_blocks(folder):
    (folder / "blocks").mkdir()
    (folder / "blocks" / "mine.py").write_text(BLOCKS[4][1])
    path = functions.path_of("mine.py")
    assert functions.about(path).keys() == {"soft_centre", "tilt"}
    for name, sizes in (("soft_centre", [1]), ("tilt", [4])):
        assert functions.tried(path, name, sizes) == {
            "outs": [["out", 1]],
            "jax": True,
            "reason": "",
        }
    names = {}
    exec(compile(BLOCKS[4][1], "guide", "exec"), names)
    half = np.float32(0.25)  # a roll of 0.5 rad
    assert names["tilt"](np.array([np.cos(half), np.sin(half), 0, 0])) == pytest.approx(
        0.5, abs=1e-4
    )


def test_a_recorded_display_is_read(tmp_path):
    rec = Recorder(tmp_path, {"vehicle": "x"})
    d = {"block": "display_1", "title": "", "unit": "", "names": [], "rate": 60, "n": 3}
    for k in range(60):
        rec.signals([d], [k / 60], [np.array([[0.1, -3.0 if k == 30 else 0.0, 1.0]])])
    rec.close()
    names = {}
    exec(BLOCKS[5][1], names)
    assert names["turn_rate"](rec.path) == pytest.approx((0.5, 3.0))
