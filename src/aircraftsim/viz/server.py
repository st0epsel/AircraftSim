"""FastAPI app: static viewer, live WebSocket, and the trajectory-log API.

GET  /                  viewer (index.html)
WS   /ws/live           hello + StateFrames out, ControlFrames / commands in
GET  /api/logs          all recordings, with world, aircraft, duration and outcome
GET  /api/logs/{name}   one of them as {meta, episodes:[{t, pos, quat}]} (decimated)
GET  /api/trajectories  ghosts and lines available for a world and aircraft
GET  /api/trajectory    one of them, by id
     /api/code          the user's flight code, see code_api.py
     /api/maps          the map editor, see maps_api.py
     /landscapes/{name}/{file}   finished landscapes of maps/landscapes/
     /api/hangar, /api/parts   the aircraft editor (``hangar_api.py``)
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
import re
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from ..sim import landscapes
from ..sim.maps import WORLDS
from .diagrams_api import diagrams_router
from .hangar_api import create_router
from .maps_api import maps_router
from .runs import RunStore
from .setups_api import setups_router

STATIC = Path(__file__).parent / "static"
log = logging.getLogger("aircraftsim.server")


def page() -> str:
    """The viewer page, with all its files under ``/static/v<version>/``. The version changes
    with every change of a file, so a browser can never mix old scripts from its cache with new
    ones: that leaves a dead page, because the modules no longer fit together."""
    files = sorted(p for p in STATIC.rglob("*") if p.is_file())
    state = [(str(p), p.stat().st_mtime_ns, p.stat().st_size) for p in files]
    version = hashlib.sha1(repr(state).encode()).hexdigest()[:10]
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    return html.replace("/static/", f"/static/v{version}/")


class FreshStaticFiles(StaticFiles):
    """Static files with an optional version in front of the path (see ``page``). Browsers
    revalidate them on every load (cheap: ETag, 304)."""

    def get_path(self, scope) -> str:
        return re.sub(r"^v[0-9a-f]{10}[/\\]", "", super().get_path(scope))

    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache"
        return response


def create_app(session=None, log_dir: str | Path = "logs") -> FastAPI:
    log_dir = Path(log_dir)
    runs = RunStore(log_dir)
    clients: set[WebSocket] = set()

    async def broadcast(text: str):
        dead = []
        for ws in list(clients):
            try:
                await ws.send_text(text)
            except Exception:  # noqa: BLE001 - client went away
                dead.append(ws)
        for ws in dead:
            clients.discard(ws)

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI):
        task = None
        if session is not None:
            task = asyncio.create_task(session.run(broadcast))
        try:
            yield
        finally:
            if task is not None:
                hangar.jobs.stop_all()
                map_maker.builder.stop()
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
                session.close()

    app = FastAPI(title="AircraftSim viewer", lifespan=lifespan)
    app.mount("/static", FreshStaticFiles(directory=STATIC), name="static")

    hangar = create_router(session)
    app.include_router(hangar)
    app.include_router(setups_router(session))
    app.include_router(diagrams_router(session))
    map_maker = maps_router(session)
    app.include_router(map_maker)

    @app.get("/landscapes/{name}/{file}")
    def landscape(name: str, file: str, request: Request):
        """One file of a landscape. Browsers ask each time whether it is still the same."""
        try:
            path = landscapes.folder(name) / Path(file).name
        except KeyError:
            raise HTTPException(404) from None
        if file.startswith(".") or not path.is_file():
            raise HTTPException(404, f"no {file} in the landscape {name}")
        known = path.stat()
        tag = f'"{known.st_mtime_ns:x}-{known.st_size:x}"'
        headers = {"Cache-Control": "no-cache", "ETag": tag}
        if request.headers.get("if-none-match") == tag:
            return Response(status_code=304, headers=headers)
        return FileResponse(path, headers=headers)

    @app.get("/")
    async def index():
        return HTMLResponse(page(), headers={"Cache-Control": "no-cache"})

    @app.post("/api/quit")
    async def leave(request: Request, sure: bool = False):
        """End the program. While something is computed, only if the user is sure."""
        if request.headers.get("x-aircraftsim") is None:  # another site
            raise HTTPException(403, "missing header X-AircraftSim")
        stop = getattr(app.state, "stop", None)
        if stop is None:
            raise HTTPException(409, "this server can't be stopped from here")
        if (busy := hangar.jobs.running() + map_maker.builder.running()) and not sure:
            return {"closing": False, "running": busy}
        stop()
        return {"closing": True}

    @app.get("/api/logs")
    def logs():  # sync, like all that read files: they run in a worker thread
        return runs.recordings()

    @app.get("/api/logs/{name:path}")
    def get_log(name: str, max_points: int = 3000):
        data = runs.recording(name, max_points)
        if data is None:
            raise HTTPException(404, "log not found")
        return data

    @app.get("/api/trajectories")
    def trajectories(world: str, vehicle: str, start: str = "gate"):
        return runs.trajectories(world, vehicle, start)

    @app.get("/api/trajectory")
    def trajectory(id: str, world: str, vehicle: str, start: str = "gate"):
        data = runs.load(id, world, vehicle, start)
        if data is None:
            raise HTTPException(404, "trajectory not found")
        return data

    @app.get("/api/status")
    async def status():
        return {"live": session is not None, "log_dir": str(log_dir)}

    @app.websocket("/ws/live")
    async def ws_live(ws: WebSocket):
        await ws.accept()
        if session is None:
            worlds = [w.as_dict() for w in WORLDS.values()]
            hello = {"type": "hello", "live": False, "vehicles": [], "current": None, "info": None}
            await ws.send_text(json.dumps({**hello, "worlds": worlds}))
        else:
            await ws.send_text(json.dumps(await asyncio.to_thread(session.hello)))
        clients.add(ws)
        try:
            while True:
                text = await ws.receive_text()
                if session is None:
                    continue
                try:
                    msg = json.loads(text)
                except json.JSONDecodeError:
                    continue
                if msg.get("type") in ("world", "reset", "hangar"):
                    # May compute a trim: keep the event loop free. (An aircraft is loaded in a
                    # thread of its own: ``session.choose``.)
                    await asyncio.to_thread(session.handle, msg)
                else:
                    session.handle(msg)
        except WebSocketDisconnect:
            pass
        finally:
            clients.discard(ws)

    return app
