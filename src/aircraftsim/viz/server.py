"""FastAPI app: static viewer, live WebSocket, and the trajectory-log API.

GET  /                  viewer (index.html)
WS   /ws/live           hello + StateFrames out, ControlFrames / commands in
GET  /api/logs          list of logs in the log directory
GET  /api/logs/{name}   one log as {meta, episodes:[{t, pos, quat}]} (decimated)
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from pathlib import Path

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .recorder import list_logs, load_log

STATIC = Path(__file__).parent / "static"
log = logging.getLogger("aircraftsim.server")


def create_app(session=None, log_dir: str | Path = "logs") -> FastAPI:
    log_dir = Path(log_dir)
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
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
                session.close()

    app = FastAPI(title="AircraftSim viewer", lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/")
    async def index():
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})

    @app.get("/api/logs")
    async def logs():
        return list_logs(log_dir)

    @app.get("/api/logs/{name}")
    async def get_log(name: str, max_points: int = 3000):
        p = (log_dir / name).resolve()
        if p.parent != log_dir.resolve() or not p.exists():
            raise HTTPException(404, "log not found")
        return load_log(p, max_points=max_points)

    @app.get("/api/status")
    async def status():
        return {"live": session is not None, "log_dir": str(log_dir)}

    @app.websocket("/ws/live")
    async def ws_live(ws: WebSocket):
        await ws.accept()
        if session is None:
            await ws.send_text(
                json.dumps({"type": "hello", "vehicles": [], "current": None, "info": None})
            )
        else:
            await ws.send_text(json.dumps(session.hello()))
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
                if msg.get("type") in ("vehicle", "reset"):
                    # May compile or compute trim (up to seconds): keep the event loop free.
                    await asyncio.to_thread(session.handle, msg)
                else:
                    session.handle(msg)
        except WebSocketDisconnect:
            pass
        finally:
            clients.discard(ws)

    return app
