"""Virtual wind tunnel (docs/concepts/wind-tunnel.md): ``base`` what a flow solver has to do,
``openfoam`` the first one, ``sweep`` which points are computed, ``picture`` what the flow
looks like there, ``fit`` the aerodynamic table."""

from __future__ import annotations

import argparse


def options(p: argparse.ArgumentParser):
    p.add_argument("name", help="folder name of the aircraft (aircraftsim list)")
    p.add_argument("--mesh", choices=("coarse", "medium", "fine", "own"),
                   default="medium", help="own: as set in the editor")  # fmt: skip
    p.add_argument(
        "--full",
        action="store_true",
        help="a full table for every control surface, instead of one run each",
    )
    p.add_argument("--alpha", type=float, help="only one test at this angle of attack")
    p.add_argument("--tilt", type=float, help="angle of the tilt mounts, for a test or a mesh")
    p.add_argument("--beta", type=float, default=0.0, help="its sideslip (default 0)")
    p.add_argument("--speed", type=float, help="its speed in m/s (default: cruise)")
    p.add_argument(
        "--deflect",
        nargs="*",
        default=[],
        metavar="ID=DEG",
        help="its control surfaces: s1=10 s2=10",
    )
    p.add_argument(
        "--mesh-only", action="store_true", help="only build the mesh (with --deflect, --beta)"
    )
    p.add_argument("--whole", action="store_true", help="and of the whole aircraft, not half")
    p.add_argument(
        "--cores", type=int, help="processes per point (default: 4, more from 20 cores on)"
    )
    p.add_argument("--parallel", type=int, metavar="N", help="points computed at the same time")
