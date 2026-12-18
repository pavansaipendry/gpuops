"""Command line entry point.

gpuops serve                      # stdio, for Claude Code / Claude Desktop / MCP Inspector
gpuops serve --transport http     # Streamable HTTP on :8000/mcp, ingest on the same port
                                  # (beyond localhost it needs GPUOPS_AUTH_ISSUER set)
gpuops migrate                    # create the database tables
gpuops register NAME              # watch a job gpuops does not launch: prints the env it reports with
"""

from __future__ import annotations

import argparse
import os
import shlex
import sys

import anyio

from .config import Settings


def _serve_stdio(settings: Settings) -> None:
    from .server import App, serve_ingest

    app = App(settings)

    async def main() -> None:
        async with serve_ingest(app), app.sweeper():
            await app.mcp.run_stdio_async()

    anyio.run(main)


def _serve_http(settings: Settings, host: str, port: int, allow_insecure: bool) -> int:
    from .server import App, InsecureBind, serve_http

    app = App(settings)
    try:
        anyio.run(lambda: serve_http(app, host, port, allow_insecure=allow_insecure))
    except InsecureBind as exc:
        print(f"gpuops: {exc}", file=sys.stderr)
        return 2
    return 0


def _register(settings: Settings, name: str, owner: str, fmt: str) -> int:
    """Register an external run straight in the database, for a person at a shell. The server checks the
    token against its own GPUOPS_INGEST_SECRET, so both have to use the same one."""
    if not os.environ.get("GPUOPS_INGEST_SECRET"):
        print(
            "gpuops: set GPUOPS_INGEST_SECRET to the server's value first. Without it this command would sign "
            "the token with a throwaway key the server does not know. Or call the register_run tool instead.",
            file=sys.stderr,
        )
        return 2
    from .db import Database
    from .service import register_external_run
    from .store import RunStore

    db = Database(settings.database_url)
    try:
        db.migrate()
        registered = register_external_run(settings, RunStore(db), name, owner=owner)
    finally:
        db.close()
    if fmt == "json":
        print(registered.model_dump_json(indent=2))
    else:
        for key, value in registered.env.items():
            print(f"export {key}={shlex.quote(value)}")
    print(f"gpuops: registered run {registered.run.id} ({name}) for {owner}", file=sys.stderr)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="gpuops", description="MCP server for operating ML training runs.")
    sub = parser.add_subparsers(dest="command", required=True)
    serve = sub.add_parser("serve", help="run the MCP server")
    serve.add_argument("--transport", choices=["stdio", "http"], default="stdio")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument(
        "--allow-insecure",
        action="store_true",
        help="serve HTTP beyond localhost with no sign-in (every caller can spend; only for a private network)",
    )
    sub.add_parser("migrate", help="create database tables")
    register = sub.add_parser(
        "register",
        help="watch a training job gpuops does not launch",
        description="Create a run for a job that trains elsewhere and print the env vars its reporter needs, "
        'ready for `eval "$(gpuops register NAME)"`.',
    )
    register.add_argument("name", help="a short human label for the run")
    register.add_argument(
        "--owner", default="local", help="who owns the run: 'local' over stdio, else the `sub` of your sign-in token"
    )
    register.add_argument("--format", choices=["env", "json"], default="env")
    args = parser.parse_args(argv)

    settings = Settings.from_env()
    if args.command == "migrate":
        from .db import Database

        Database(settings.database_url).migrate()
        print("database ready", file=sys.stderr)
    elif args.command == "register":
        return _register(settings, args.name, args.owner, args.format)
    elif args.command == "serve":
        from .telemetry import setup

        setup()
        if args.transport == "stdio":
            _serve_stdio(settings)
        else:
            return _serve_http(settings, args.host, args.port, args.allow_insecure)
    return 0


if __name__ == "__main__":
    sys.exit(main())
