"""Standalone web server entrypoint — `python -m anomaly_lab.serve`.

1. **Binds the listening socket before announcing readiness.** With `ANOMALY_LAB_PORT=0` the OS
   assigns a free port without a bind → close → re-bind race.
2. **stdout carries only the JSON ready/error event**, keeping uvicorn logs on stderr so tools
   like `scripts/gen-api-types.sh` can parse the port cleanly.
3. **Serves the built React studio** when `--static-dir` or `ANOMALY_LAB_STATIC_DIR` (or the
   checkout's `frontend/dist/`) is present.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import json
import logging
import os
import sys
import threading
import time
import webbrowser
from pathlib import Path
from typing import Any

import uvicorn

from anomaly_lab.api.app import create_app
from anomaly_lab.config import Settings, default_static_dir, get_settings
from anomaly_lab.db.migrate import SchemaVersionError, apply_schema

logger = logging.getLogger("anomaly_lab.serve")

WATCHDOG_POLL_SECONDS = 1.0
WATCHDOG_GRACE_SECONDS = 3.0


def _stderr_log_config() -> dict[str, Any]:
    """uvicorn's default log config writes to stdout; move it to stderr."""
    config = copy.deepcopy(uvicorn.config.LOGGING_CONFIG)
    for handler in config["handlers"].values():
        if handler.get("stream") == "ext://sys.stdout":
            handler["stream"] = "ext://sys.stderr"
    return config


def _parent_is_alive(parent_pid: int) -> bool:
    """Signal 0 checks for the existence of a process without touching it.

    Deliberately *not* `os.getppid() == parent_pid`: the shell launches this process via
    `uv run`, which may sit in between as an intermediate process, so the immediate parent
    is not necessarily the shell. Probing the recorded pid works either way — and it also
    covers the case where an intermediate process fails to forward SIGTERM.
    """
    try:
        os.kill(parent_pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        # The pid exists but belongs to another user. Assume alive rather than exit.
        return True
    return True


def _start_orphan_watchdog(server: uvicorn.Server, parent_pid: int) -> None:
    def watch() -> None:
        while _parent_is_alive(parent_pid):
            time.sleep(WATCHDOG_POLL_SECONDS)

        # The parent's end of the pipe is closed, so any write here may raise.
        with contextlib.suppress(OSError, ValueError):
            logger.warning("Parent process %d is gone; shutting down.", parent_pid)

        server.should_exit = True
        time.sleep(WATCHDOG_GRACE_SECONDS)
        # Hard exit: an orphaned sidecar holding a port is worse than a skipped teardown.
        os._exit(1)

    threading.Thread(target=watch, name="orphan-watchdog", daemon=True).start()


def _announce_fatal(message: str) -> None:
    """Say why the sidecar will not start, on both streams.

    stdout carries it as an `error` event in the ADR-0009 envelope, which the desktop shell
    shows as the headline of its startup-failure page; stderr carries the same sentence for
    a terminal, without a traceback, because the sentence is the whole explanation.
    """
    sys.stdout.write(json.dumps({"ev": "error", "message": message}) + "\n")
    sys.stdout.flush()
    sys.stderr.write(message + "\n")
    sys.stderr.flush()


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the visual-anomaly-lab local web server.")
    parser.add_argument("--host", default=None, help="Bind host (defaults to ANOMALY_LAB_HOST).")
    parser.add_argument(
        "--port", type=int, default=None, help="Bind port (defaults to ANOMALY_LAB_PORT)."
    )
    parser.add_argument(
        "--static-dir",
        type=Path,
        default=None,
        help="Built SPA directory to serve (defaults to frontend/dist when present).",
    )
    parser.add_argument(
        "--no-static",
        action="store_true",
        help="Serve the API only without mounting a static frontend bundle.",
    )
    parser.add_argument(
        "--open",
        dest="open_browser",
        action="store_true",
        help="Open the local web studio in the default browser once ready.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args([] if argv is None else argv)
    base: Settings = get_settings()
    static_dir: Path | None
    if args.no_static:
        static_dir = None
    elif args.static_dir is not None:
        static_dir = args.static_dir.expanduser().resolve()
    elif base.static_dir is not None:
        static_dir = base.static_dir
    else:
        static_dir = default_static_dir()

    settings = base.model_copy(
        update={
            "host": args.host if args.host is not None else base.host,
            "port": args.port if args.port is not None else base.port,
            "static_dir": static_dir,
        }
    )
    settings.ensure_directories()

    # Open the catalogue before announcing readiness.
    try:
        apply_schema(settings.db_path)
    except SchemaVersionError as exc:
        _announce_fatal(str(exc))
        return 1

    config = uvicorn.Config(
        create_app(settings),
        host=settings.host,
        port=settings.port,
        log_config=_stderr_log_config(),
        access_log=False,
    )
    server = uvicorn.Server(config)

    sock = config.bind_socket()
    port = int(sock.getsockname()[1])

    if settings.parent_pid is not None:
        _start_orphan_watchdog(server, settings.parent_pid)

    sys.stdout.write(json.dumps({"ev": "ready", "port": port, "pid": os.getpid()}) + "\n")
    sys.stdout.flush()

    if args.open_browser:
        url = f"http://{settings.host}:{port}"
        threading.Timer(0.25, lambda: webbrowser.open(url)).start()

    server.run(sockets=[sock])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
