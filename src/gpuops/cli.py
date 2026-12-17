"""Command line entry point.

gpuops serve                      # stdio, for Claude Code / Claude Desktop / MCP Inspector
gpuops serve --transport http     # Streamable HTTP on :8000/mcp, ingest on the same port
gpuops migrate                    # create the database tables
"""

from __future__ import annotations

import argparse
import sys

import anyio

from .config import Settings


def _serve_stdio(settings: Settings) -> None:
    from .server import App, serve_ingest

    app = App(settings)

    async def main() -> None:
        async with serve_ingest(app):
            await app.mcp.run_stdio_async()

    anyio.run(main)


def _serve_http(settings: Settings, host: str, port: int) -> None:
    import uvicorn

    from .server import App

    app = App(settings)
    for route in app.ingest.routes():
        app.mcp.custom_route(route.path, methods=sorted(route.methods or []))(route.endpoint)
    uvicorn.run(app.mcp.streamable_http_app(host=host), host=host, port=port, log_level="info")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="gpuops", description="MCP server for operating ML training runs.")
    sub = parser.add_subparsers(dest="command", required=True)
    serve = sub.add_parser("serve", help="run the MCP server")
    serve.add_argument("--transport", choices=["stdio", "http"], default="stdio")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    sub.add_parser("migrate", help="create database tables")
    args = parser.parse_args(argv)

    settings = Settings.from_env()
    if args.command == "migrate":
        from .db import Database

        Database(settings.database_url).migrate()
        print("database ready", file=sys.stderr)
    elif args.command == "serve":
        if args.transport == "stdio":
            _serve_stdio(settings)
        else:
            _serve_http(settings, args.host, args.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
