"""Crash / touchdown detection (display only): detector logic, per-frame contact peaks
from the JAX core, the JSBSim reference, and that detection never changes the dynamics."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aircraftsim.aircraft import REGISTRY, lookup
from aircraftsim.fdm.rigid_body import RigidBodyState
from aircraftsim.fdm.rotations import quat_from_euler, quat_to_dcm
from aircraftsim.fdm.types import Command, Environment
from aircraftsim.fdm.vehicle import substeps
from aircraftsim.sim.crash import CrashDetector, CrashLimits, contact_peaks
from aircraftsim.sources.fdm_source import FDMSource
from aircraftsim.viz.protocol import ControlFrame

VTOL = ("winged_quad", "tiltrotor")
LIM = CrashLimits(names=("wheel", "tip"), gear=(True, False), vn_gear=2.0, vn_structure=1.0,
                  load_factor=5.0)  # fmt: skip


def rep(vn=(0.0, 0.0), load=0.0, touched=False, on_ground=False):
    return {"impact_vn": list(vn), "load_factor": load, "touched": touched, "on_ground": on_ground}


def test_detector_touchdown_then_latching_crash():
    d = CrashDetector(LIM)
    assert d.update(0.0, rep()) == []
    ev = d.update(1.0, rep((1.2, 0.0), load=1.5, touched=True, on_ground=True))
    assert [e["kind"] for e in ev] == ["touchdown"] and abs(ev[0]["sink"] - 1.2) < 1e-9
    assert d.crash is None
    # rolling on the ground: no new touchdown events
    assert d.update(1.1, rep((0.1, 0.0), load=1.0, touched=True, on_ground=True)) == []
    ev = d.update(1.2, rep((0.0, 1.4), load=1.0, touched=True, on_ground=True))
    assert ev[-1]["kind"] == "crash" and d.crash["reason"] == "structure_strike"
    assert d.crash["point"] == "tip"
    first = d.crash
    d.update(1.3, rep((5.0, 0.0), load=9.0, touched=True, on_ground=True))
    assert d.crash is first  # latched until reset
    d.reset()
    assert d.crash is None


@pytest.mark.parametrize(
    "vn, load, reason",
    [((2.5, 0.0), 1.0, "hard_landing"), ((0.5, 0.0), 6.0, "overload"), ((1.9, 0.9), 4.9, None)],
)
def test_detector_criteria(vn, load, reason):
    d = CrashDetector(LIM)
    d.update(0.0, rep(vn, load, touched=True, on_ground=True))
    assert (d.crash or {}).get("reason") == reason


def _drop(name, height, euler=(0.0, 0.0, 0.0), seconds=1.0):
    """Drop a vehicle from rest with its lowest contact point ``height`` above the ground;
    returns the detector events and the frames' peak gear sink speed."""
    src = FDMSource(lookup(name), frame_hz=60.0)
    v = src.vehicle
    q = quat_from_euler(*euler)
    pts_ned_z = (np.asarray(v.contacts.points) @ np.asarray(quat_to_dcm(q)).T)[:, 2]
    rb = RigidBodyState.make(pos=(0.0, 0.0, -(pts_ned_z.max() + height)), quat=q)
    src.state = v.make_state(rb)
    det = CrashDetector(src.crash_limits)
    det.reset(on_ground=False)
    events, peak = [], 0.0
    for _ in range(int(seconds * 60)):
        f = src.step(ControlFrame(sticks=[0, 0, 0, 0], aux=[1.0, 0, 0, 0]), 1 / 60)
        peak = max(peak, max(f["contact"]["impact_vn"]))
        events += det.update(f["t"], f["contact"])
    return events, peak, det


def test_gentle_drop_is_a_touchdown_hard_drop_a_crash():
    ev, peak, det = _drop("aerosonde", 0.05)
    assert [e["kind"] for e in ev] == ["touchdown"]
    assert abs(peak - np.sqrt(2 * 9.80665 * 0.05)) < 0.1  # touchdown sink = free-fall speed
    ev, peak, det = _drop("aerosonde", 0.5)
    assert det.crash is not None and det.crash["reason"] == "hard_landing"
    assert abs(det.crash["value"] - np.sqrt(2 * 9.80665 * 0.5)) < 0.2


def test_quad_landing_on_its_back_is_a_structure_strike():
    ev, _, det = _drop("quad_x250", 0.3, euler=(np.pi, 0.0, 0.0))
    assert det.crash is not None and det.crash["reason"] == "structure_strike"
    assert det.crash["point"].startswith("frame top")


def test_peaks_do_not_change_the_dynamics():
    v = REGISTRY["aerosonde"].build()
    env = Environment.make()
    rb = RigidBodyState.make(pos=(0.0, 0.0, -0.6))
    s = v.make_state(rb)
    cmd = Command.make()
    key = jax.random.PRNGKey(0)
    a, _ = substeps(v, env, s, cmd, key, 1 / 240, 60)
    b, out = substeps(v, env, s, cmd, key, 1 / 240, 60, peaks=contact_peaks)
    assert all(
        bool(jnp.all(x == y)) for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True)
    )
    assert set(out["peaks"]) == {"impact_vn", "gear_load", "touching"}


def test_jsbsim_reference_reports_hard_landing():
    import jsbsim

    from aircraftsim.sources.jsbsim_source import JSBSimSource

    src = JSBSimSource()
    src.reset("runway")
    f = jsbsim.FGFDMExec(None)
    f.set_debug_level(0)
    f.load_model("c172p")
    f.set_dt(src.dt)
    f["ic/terrain-elevation-ft"] = 0.0
    f["ic/h-agl-ft"] = 4.5 + 3.0  # gear ~0.9 m above the runway -> ~4.2 m/s at touchdown
    f["ic/vc-kts"] = 0.0
    f.run_ic()
    src.fdm = f
    det = CrashDetector(src.crash_limits)
    for _ in range(90):
        fr = src.step(ControlFrame(sticks=[0, 0, 0, 0]), 1 / 60)
        det.update(fr["t"], fr["contact"])
    assert det.crash is not None and det.crash["reason"] == "hard_landing"
    assert 3.0 < det.crash["value"] < 4.6


def gear_level_pitch(vehicle, gear) -> float:
    """Pitch angle at which all gear points touch the ground together (three-point attitude
    for the C172; ~0 for the quad and the flying wing)."""
    pts = np.asarray(vehicle.contacts.points)[np.asarray(gear)]
    th = np.linspace(-0.2, 0.2, 4001)
    z = -pts[:, 0, None] * np.sin(th) + pts[:, 2, None] * np.cos(th)
    return float(th[np.argmin(np.ptp(z, axis=0))])


@pytest.mark.parametrize("attitude", ["level fuselage", "all gear together"])
@pytest.mark.parametrize("name", ["aerosonde", "quad_x250", "c172p", "flying_wing", *VTOL])
def test_sink_rate_governs_gear_touchdowns(name, attitude):
    """A drop just below the gear's sink limit is a touchdown, just above it a hard landing:
    the load-factor backstop must not fire first (keeps the limits consistent). Checked with
    the fuselage level and in the attitude where all gear hit at once (largest load spike)."""
    lim = lookup(name).crash
    g = 9.80665
    th = 0.0
    if attitude == "all gear together":
        th = gear_level_pitch(lookup(name).build(), lim.gear)
    _, _, det = _drop(name, (0.85 * lim.vn_gear) ** 2 / (2 * g), euler=(0.0, th, 0.0))
    assert det.crash is None, det.crash
    _, _, det = _drop(name, (1.25 * lim.vn_gear) ** 2 / (2 * g), euler=(0.0, th, 0.0))
    assert det.crash is not None and det.crash["reason"] == "hard_landing", det.crash
