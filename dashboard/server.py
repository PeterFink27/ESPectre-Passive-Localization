"""Local Starlette dashboard served from the tracker process."""

from __future__ import annotations

import asyncio
from pathlib import Path

from starlette.applications import Starlette
from starlette.responses import FileResponse, JSONResponse, PlainTextResponse
from starlette.routing import Mount, Route, WebSocketRoute
from starlette.staticfiles import StaticFiles
from starlette.websockets import WebSocketDisconnect

STATIC_DIR = Path(__file__).resolve().parent / "static"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765


def create_app(hub):
    async def index(_request):
        return FileResponse(STATIC_DIR / "index.html")

    async def api_state(_request):
        return JSONResponse(hub.snapshot())

    async def api_label(request):
        try:
            data = await request.json()
        except Exception:
            data = {}
        command = (
            data.get("command")
            or data.get("key")
            or data.get("label")
            or ""
        )
        result = await hub.apply_browser_label(command)
        status = 200 if result.get("ok") else 400
        return JSONResponse(result, status_code=status)

    async def websocket_endpoint(websocket):
        await websocket.accept()
        await hub.register(websocket)
        try:
            while True:
                message = await websocket.receive_json()
                if not isinstance(message, dict):
                    continue
                if message.get("type") == "label":
                    await hub.apply_browser_label(
                        message.get("command") or message.get("label")
                    )
                elif message.get("type") == "ping":
                    await websocket.send_json({"type": "pong"})
        except WebSocketDisconnect:
            pass
        finally:
            hub.unregister(websocket)

    async def health(_request):
        return PlainTextResponse("ok")

    return Starlette(
        routes=[
            Route("/", index),
            Route("/api/state", api_state),
            Route("/api/label", api_label, methods=["POST"]),
            Route("/health", health),
            WebSocketRoute("/ws", websocket_endpoint),
            Mount("/static", StaticFiles(directory=STATIC_DIR), name="static"),
        ]
    )


async def start_dashboard(hub, host=DEFAULT_HOST, port=DEFAULT_PORT):
    import uvicorn

    app = create_app(hub)
    config = uvicorn.Config(
        app,
        host=host,
        port=port,
        log_level="warning",
        access_log=False,
    )
    server = uvicorn.Server(config)
    server.install_signal_handlers = False
    task = asyncio.create_task(server.serve())
    while not server.started and not task.done():
        await asyncio.sleep(0.05)
    if task.done() and not server.started:
        await task
        raise RuntimeError(
            f"Dashboard failed to bind {host}:{port}"
        )
    return server, task


def dashboard_url(host=DEFAULT_HOST, port=DEFAULT_PORT):
    return f"http://{host}:{port}/"
