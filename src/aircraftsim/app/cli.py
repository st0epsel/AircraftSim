"""Command line entry point: ``aircraftsim fly`` / ``aircraftsim view``."""

from __future__ import annotations

import argparse
import logging
import os

from ..sim.worlds import DEFAULT_WORLD, WORLDS


def _serve(app, host: str, port: int):
    import uvicorn

    print(f"\n  AircraftSim viewer: http://localhost:{port}   (Windows browser works for WSL)\n")
    uvicorn.run(app, host=host, port=port, log_level="warning")


def main(argv=None):
    p = argparse.ArgumentParser(prog="aircraftsim")
    sub = p.add_subparsers(dest="cmd", required=True)

    fly = sub.add_parser("fly", help="live simulation + viewer (fly with the RC transmitter)")
    fly.add_argument("--vehicle", default="aerosonde")
    fly.add_argument(
        "--spawn", help="air, runway, ground, launch or gate (default: gate, else air)"
    )
    fly.add_argument("--world", default=DEFAULT_WORLD, choices=list(WORLDS))
    fly.add_argument(
        "--host", default="127.0.0.1", help="use 0.0.0.0 to allow other machines / WSL NAT"
    )
    fly.add_argument("--port", type=int, default=8000)
    fly.add_argument("--log-dir", default="logs")
    fly.add_argument(
        "--no-record",
        action="store_true",
        help="no flight logs (finished race runs are still kept)",
    )
    fly.add_argument("--frame-hz", type=float, default=60.0)

    view = sub.add_parser("view", help="serve recorded logs (no live simulation)")
    view.add_argument("log_dir", nargs="?", default="logs")
    view.add_argument("--host", default="127.0.0.1")
    view.add_argument("--port", type=int, default=8000)

    sub.add_parser("list", help="list available vehicles")

    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    if args.cmd == "list":
        from ..aircraft import REGISTRY

        for e in REGISTRY.values():
            print(f"{e.name:14s} {e.kind:11s} {e.title}  spawns={','.join(e.spawns)}")
        print(
            f"{'jsbsim_c172p':14s} {'fixed_wing':11s} JSBSim reference c172p (non-differentiable)"
        )
        return

    from ..viz.server import create_app

    if args.cmd == "view":
        _serve(create_app(None, args.log_dir), args.host, args.port)
        return

    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    from .live import LiveSession

    session = LiveSession(
        vehicle=args.vehicle,
        spawn=args.spawn,
        frame_hz=args.frame_hz,
        log_dir=args.log_dir,
        record=not args.no_record,
        world=args.world,
    )
    print(f"compiling {args.vehicle} ...")
    session.select(args.vehicle, args.spawn)
    _serve(create_app(session, args.log_dir), args.host, args.port)


if __name__ == "__main__":
    main()
