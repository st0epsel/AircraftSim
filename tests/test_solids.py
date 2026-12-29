"""Control surfaces cut out of closed bodies (docs/concepts/aircraft-editor.md, section 4)."""

import numpy as np
import pytest

from aircraftsim.hangar import mass, spec, stl
from aircraftsim.hangar.tunnel import sweep

from . import hangar_models as models

pytest.importorskip("manifold3d")
from aircraftsim.hangar import solids  # noqa: E402


def box(size, at=(0, 0, 0)):
    c = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)]) - [1, 0.5, 0.5]
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    tri = np.array([[c[q[0]], c[q[i]], c[q[i + 1]]] for q in quads for i in (1, 2)])
    return sweep.outward(tri * np.array(size) + np.array(at))


def flap(a, b, **more):
    return spec.Surface(id="f", name="Flap", hinge=(a, b), **more)


def closed(tri):
    bodies = stl.split(tri)
    assert len(bodies) == 1 and stl.is_closed(bodies[0][1])
    return mass.solid(*bodies[0])[0]


@pytest.mark.parametrize("upright", [False, True])
def test_a_flap_turns_as_a_solid(upright):
    """A plate 200 x 1200 x 20 mm, its flap 50 mm deep: closed at every angle, with flat ends at
    right angles to the hinge, and the gap beside them at every deflection."""
    swap = (lambda p: p[..., [0, 2, 1]]) if upright else (lambda p: p)
    plate = sweep.outward(swap(box([0.2, 1.2, 0.02])))
    s = flap(*(tuple(swap(np.array(p)).tolist()) for p in ((-0.15, -0.4, 0), (-0.15, 0.5, 0))))
    v0, gaps = 0.2 * 1.2 * 0.02, 2 * 0.001 * 0.05 * 0.02
    cut = solids.cut(plate, [s])
    for deg in (0, 10, -10, 30, -30):
        out = cut.turned({"f": deg})
        # At the hinge a wedge opens on one side and is filled; on the other as much overlaps.
        assert closed(out) == pytest.approx(v0 - gaps, rel=1e-3), deg
        p = swap(out).reshape(-1, 3)
        moved = p[p[:, 0] < -0.15 - 0.03]
        inside = moved[(moved[:, 1] > -0.4005) & (moved[:, 1] < 0.5005)]
        turn = np.radians(deg) * (-1 if upright else 1)  # fins: to the right is positive
        far = inside[np.argsort(inside[:, 0])][:4].mean(0)
        assert abs(far[2]) == pytest.approx(0.05 * abs(np.sin(turn)), abs=0.0102 + 1e-6)
        np.testing.assert_allclose(sorted({*np.round(inside[:, 1], 6)}), [-0.4, 0.5])
        beside = moved[(moved[:, 1] < -0.4005) | (moved[:, 1] > 0.5005)]
        assert np.abs(beside[:, 2]).max() < 0.0101  # the plate itself stays
        assert {-0.401, 0.501} <= {*np.round(beside[:, 1], 6)}
        ends = solids.ends(out, s.hinge, s.gap)
        assert len(ends) >= 8


def test_direction_and_gap():
    """Positive: trailing edge down (z grows); without a gap the ends still are flat."""
    plate = box([0.2, 1.2, 0.02])
    s = flap((-0.15, -0.4, 0), (-0.15, 0.5, 0), gap=0)
    cut = solids.cut(plate, [s])
    assert closed(cut.turned({})) == pytest.approx(0.2 * 1.2 * 0.02, rel=1e-6)
    out = cut.turned({"f": 20}).reshape(-1, 3)
    assert out[:, 2].max() > 0.05 * np.sin(np.radians(20)) and out[:, 2].min() > -0.0101
    rest, parts = cut.shown()
    assert set(parts) == {"f"} and stl.is_closed(stl.split(parts["f"])[0][1]) and len(rest)


def test_what_cannot_be_cut():
    plate = box([0.2, 1.2, 0.02])
    with pytest.raises(solids.SolidError, match="Flap: there is nothing behind"):
        solids.cut(plate, [flap((-0.5, -0.4, 0), (-0.5, 0.5, 0))])
    with pytest.raises(solids.SolidError, match="Wing isn't a closed body"):
        solids.cut(plate[:-1], [flap((-0.15, -0.4, 0), (-0.15, 0.5, 0))], "Wing")


def test_drawn_on_the_model():
    """On a real wing shape, on one side only: the other side stays exactly as it was."""
    s, mesh = models.wing()
    x = max(s.surfaces, key=lambda x: x.hinge[0][1])
    ahead = np.array(x.hinge) + [0.03, 0, 0]
    drawn = x.model_copy(update={"body": None, "hinge": tuple(map(tuple, ahead.tolist()))})
    s = s.model_copy(update={"surfaces": [drawn]})
    turned, plain = (sweep.triangles(s, mesh, d) for d in (((x.id, 10.0),), ()))
    assert all(stl.is_closed(f) for _, f in stl.split(turned))
    left = lambda t: t[t[..., 1].max(1) < -1e-6].reshape(-1, 3)
    np.testing.assert_allclose(left(turned).min(0), left(plain).min(0), atol=1e-6)
    np.testing.assert_allclose(left(turned).max(0), left(plain).max(0), atol=1e-6)
    side, gap = sweep.side_faces(s, turned)
    assert len(side) > 10 and gap == 1.0
