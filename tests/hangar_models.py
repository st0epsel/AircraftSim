"""Aircraft for the editor's tests: the built-in flying wing as STL, and a quad without a mesh."""

import importlib.util
from functools import cache
from pathlib import Path

from aircraftsim.hangar import parts, spec, stl
from aircraftsim.hangar.surfaces import suggest_hinge


@cache
def maker():
    path = Path(__file__).parents[1] / "tools" / "make_flying_wing_stl.py"
    s = importlib.util.spec_from_file_location("make_flying_wing_stl", path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


@cache
def wing_files() -> tuple:
    return tuple((f"{k}.stl", maker().stl(v)) for k, v in maker().geometry(n_span=14).items())


def _find(kind, name):
    return next(x for x in parts.catalogue()[kind] if name in x["name"])


def part(id, kind, entry, pos, **kw):
    e = {k: entry[k] for k in ("name", "mass", "size", "data", "source")}
    return spec.Part(id=id, kind=kind, pos=pos, **e, **kw)


def propeller(name, **kw):
    e = _find("propellers", name)
    return spec.Propeller(
        **{k: e[k] for k in ("name", "diameter", "pitch", "mass", "CT", "CP")}, **kw
    )


def wing():
    """Spec and mesh of the flying wing with a 3S battery, about 0.73 kg."""
    mesh = stl.assemble(list(wing_files()), "mm", "+z", "+y")
    mass = {"wing": 0.40, "pod": 0.05, "elevon left": 0.015, "elevon right": 0.015}
    role = {"wing": "wing", "pod": "fuselage", "elevon left": "surface", "elevon right": "surface"}
    bodies = [
        spec.Body(name=n, role=role.get(n, "fin"), mass=mass.get(n, 0.01)) for n in mesh.names
    ]
    surfaces = [
        spec.Surface(id=f"s{i}", name=n, body=i, wing=0, up=25, down=25, roll=1, pitch=1,
                     hinge=tuple(map(tuple, suggest_hinge(mesh.triangles(i)))))
        for i, n in enumerate(mesh.names) if "elevon" in n
    ]  # fmt: skip
    z = 0.09
    servo = _find("servos", "SG90")
    items = [
        part("batt", "battery", _find("batteries", "3S 1300"), (-0.05, 0, z)),
        part("esc", "esc", _find("escs", "30A"), (-0.2, 0, z)),
        part("motor", "motor", _find("motors", "AT2308 KV1450"), (-0.39, 0, z - 0.02),
             propeller=propeller("8x4", side="behind"), reverse=True),
        part("rx", "receiver", _find("other", "Receiver, small"), (-0.16, 0, z)),
        part("servo1", "servo", servo, (-0.38, -0.31, 0.05)),
        part("servo2", "servo", servo, (-0.38, 0.31, 0.05)),
    ]  # fmt: skip
    s = spec.Spec(name="wing", title="Test wing", bodies=bodies, surfaces=surfaces, parts=items)
    return s, mesh


def quad(**kw):
    """The parts of a 5-inch quad like ``quad_x250``: 0.6 kg, 125 mm arms, 4S."""
    a = 0.125 / 2**0.5
    motor, esc = _find("motors", "V2306 V2 KV2400"), _find("escs", "35 A")
    items = [
        part(
            f"m{i}",
            "motor",
            motor,
            (x * a, y * a, 0.0),
            propeller=propeller("DA4022"),
            tilt=90.0,
            reverse=x != y,
        )
        for i, (x, y) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1)))
    ]
    items += [part(f"e{i}", "esc", esc, (0, 0, 0.01)) for i in range(4)]
    items.append(part("batt", "battery", _find("batteries", "4S 1300"), (0, 0, -0.03)))
    rest = 0.6 - sum(p.mass + (p.propeller.mass if p.propeller else 0) for p in items)
    frame = {"name": "Frame", "mass": rest, "size": (0.22, 0.22, 0.02), "data": {}, "source": ""}
    items.append(part("frame", "ballast", frame, (0, 0, 0.0)))
    return spec.Spec(name="quad", title="Test quad", parts=items, **kw)
