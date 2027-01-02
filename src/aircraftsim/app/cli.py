"""Command line entry point: ``aircraftsim fly`` / ``aircraftsim view``."""

from __future__ import annotations

import argparse
import contextlib
import logging
import os
import threading
from pathlib import Path

from ..aircraft import cards
from ..sim.maps import WORLDS
from ..sim.worlds import DEFAULT_WORLD

CACHE = 500e6  # bytes of compiled code to keep on disk


def _serve(app, host: str, port: int):
    import uvicorn

    print(f"\n  AircraftSim viewer: http://localhost:{port}   (Windows browser works for WSL)\n")
    print("  Stop it with Quit on the start screen, or Ctrl + C here.\n")
    config = uvicorn.Config(
        app,
        host=host,
        port=port,
        log_level="warning",
        timeout_graceful_shutdown=2,
        ws_ping_timeout=300,  # a slow computer doesn't answer while it prepares a landscape
    )
    server = uvicorn.Server(config)
    app.state.stop = lambda: setattr(server, "should_exit", True)
    server.run()
    print("\n  AircraftSim is closed.\n", flush=True)
    # An aircraft may still be compiling in the background. Nobody needs it any more, and
    # Python can't end such a thread: everything is saved, so leave at once.
    if any(t.name.startswith("load ") for t in threading.enumerate()):
        os._exit(0)


def _cache() -> Path:
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "aircraftsim"


def _keep_compiled():
    """Keep what JAX compiles on disk: an aircraft that was flown before is ready much sooner."""
    import jax

    root = _cache() / "jax"
    with contextlib.suppress(AttributeError, OSError):  # an option this version doesn't know
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.1)
        jax.config.update("jax_compilation_cache_dir", str(root))
        # (JAX's own limit needs another package.) The oldest go first.
        files = sorted((p.stat().st_mtime, p.stat().st_size, p) for p in root.glob("jit_*"))
        while files and sum(size for _, size, _ in files) > CACHE:
            files.pop(0)[2].unlink()


def _tunnel(args) -> int:
    """The same sweep as in the editor, for example on a bigger machine."""
    import time

    from ..hangar.tunnel import sweep

    try:
        p = sweep.preview(args.name, args.full, args.mesh)
    except KeyError:
        print(f"no aircraft “{args.name}” in the hangar")
        return 1
    except ValueError as e:
        print(e)
        return 1
    last = {"text": "", "at": 0.0}

    def say(error=None, text="", progress=0.0, **_):
        if error:
            print(f"\n{error}")
        point = text.split(":")[0]
        if text and (point != last["text"] or time.monotonic() - last["at"] > 15):
            print(f"{progress:4.0%}  {text}", flush=True)
            last.update(text=point, at=time.monotonic())

    if args.mesh_only:
        return sweep.work(args, say)
    if args.alpha is not None:
        print("One test. The editor shows it under “Aerodynamics”.", flush=True)
        return sweep.work(args, say)
    left = p["runs"] - p["done"]
    many = args.parallel or sweep.lanes(args.name, args.mesh, args.cores)
    minutes = p["minutes"] / (0.8 * many if many > 1 else 1)  # each is a little slower then
    time_left = f", roughly {sweep.clock(minutes)}, {many} at once" if left else ""
    print(f"{p['runs']} points, {p['done']} already done{time_left}. Ctrl+C stops, and the next")
    print("start continues there. Results: hangar/<name>/aero_tunnel.json", flush=True)
    if args.plan:
        return 0
    return sweep.work(args, say)


def main(argv=None):
    p = argparse.ArgumentParser(prog="aircraftsim")
    sub = p.add_subparsers(dest="cmd", required=True)

    fly = sub.add_parser("fly", help="live simulation + viewer (fly with the RC transmitter)")
    fly.add_argument("--vehicle", default="aerosonde")
    fly.add_argument(
        "--spawn",
        help="air, runway, ground, launch, gate or floor (default: gate, quads floor; else air)",
    )
    fly.add_argument("--world", default=DEFAULT_WORLD, help="name of a map")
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

    listing = sub.add_parser("list", help="list available vehicles")

    tunnel = sub.add_parser("tunnel", help="virtual wind tunnel for an aircraft of your own")
    from ..hangar.tunnel import options

    options(tunnel)
    tunnel.add_argument("--plan", action="store_true", help="only show how much there is to do")

    sitl = sub.add_parser("sitl", help="ArduPilot's real firmware flies the simulated aircraft")
    sitl.add_argument("--vehicle", default="quad_x250")
    sitl.add_argument("--world", default="flat", help="name of a map")
    sitl.add_argument("--spawn", help="default: on the ground")
    sitl.add_argument("--motors", help="ArduPilot's motor number of each rotor, e.g. 1,4,2,3")
    sitl.add_argument("--host", default="127.0.0.1", help="address of the viewer")
    sitl.add_argument("--port", type=int, default=8000, help="of the viewer")
    sitl.add_argument(
        "--listen", default="127.0.0.1:9002", help="where ArduPilot's packets arrive (UDP)"
    )
    sitl.add_argument("--log-dir", default="logs")
    sitl.add_argument("--no-record", action="store_true", help="no flight logs")

    for q in (fly, view, listing, tunnel, sitl):
        q.add_argument("--hangar", help="folder of your own aircraft (default: hangar)")

    for q in (fly, view, sitl):
        q.add_argument("--maps", help="folder of your own maps (default: maps)")

    args = p.parse_args(argv)
    if getattr(args, "maps", None):
        from ..sim.maps import set_root as set_maps

        set_maps(args.maps)
    if getattr(args, "world", None) and args.world not in WORLDS:
        p.error(f"no map “{args.world}”; there are: {', '.join(WORLDS)}")
    if args.hangar:
        from ..hangar.spec import set_root

        set_root(args.hangar)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    if args.cmd == "list":
        from ..aircraft import entries

        does = lambda e: " + ".join(k for k in ("hovers", "glides") if getattr(e, k))
        for e in entries():
            print(f"{e.name:14s} {does(e):15s} {e.title}  spawns={','.join(e.spawns)}")
        return

    if args.cmd == "tunnel":
        raise SystemExit(_tunnel(args))

    from ..viz.server import create_app

    if args.cmd == "view":
        _serve(create_app(None, args.log_dir), args.host, args.port)
        return

    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    if args.cmd == "sitl":
        from .sitl import start

        _keep_compiled()
        try:
            session = start(args)
        except (KeyError, ValueError, OSError) as e:
            raise SystemExit(f"{type(e).__name__}: {e}") from None
        _serve(create_app(session, args.log_dir), args.host, args.port)
        return
    from .live import LiveSession

    session = LiveSession(
        vehicle=args.vehicle,
        spawn=args.spawn,
        frame_hz=args.frame_hz,
        log_dir=args.log_dir,
        record=not args.no_record,
        world=args.world,
    )
    _keep_compiled()
    cards.keep(_cache() / "cards.json")
    session.choose(args.vehicle, args.spawn)  # the page is there at once, the aircraft follows
    _serve(create_app(session, args.log_dir), args.host, args.port)


if __name__ == "__main__":
    main()
