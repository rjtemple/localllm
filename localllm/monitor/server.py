"""Server launcher — ties all monitor layers together."""

import asyncio
import logging
import os
import platform
import signal
import subprocess
import sys
from pathlib import Path

import click
import uvicorn

from localllm.monitor.store import Store, DEFAULT_DB_PATH
from localllm.monitor.collector import SessionFileTailer
from localllm.monitor.api import create_app

PID_FILE = Path.home() / ".local" / "share" / "localllm" / "monitor.pid"
LOG_FILE = Path.home() / ".local" / "share" / "localllm" / "monitor.log"

logger = logging.getLogger(__name__)


def _open_browser(port: int):
    url = f"http://localhost:{port}"
    system = platform.system()
    try:
        if system == "Darwin":
            subprocess.Popen(["open", url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        elif system == "Linux":
            subprocess.Popen(["xdg-open", url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except FileNotFoundError:
        pass


def run_monitor(port: int = 8741, open_browser: bool = True, backfill_days: int = 90, daemon: bool = False):
    if daemon:
        _daemonize(port, backfill_days)
        return

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    store = Store()
    tailer = SessionFileTailer(store)

    # Backfill historical data
    click.echo(f"Backfilling {backfill_days} days of session history...")
    tailer.backfill(days=backfill_days)

    app = create_app(store)

    # Start the file tailer as a background task
    @app.on_event("startup")
    async def start_tailer():
        asyncio.create_task(tailer.run())

    @app.on_event("shutdown")
    async def stop_tailer():
        tailer.stop()

    click.echo(f"LocalLLM Monitor → http://localhost:{port}")

    if open_browser:
        # Delay browser open slightly so server is ready
        import threading
        threading.Timer(1.5, _open_browser, args=[port]).start()

    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")


def _daemonize(port: int, backfill_days: int):
    """Fork into background and write PID file."""
    PID_FILE.parent.mkdir(parents=True, exist_ok=True)

    if PID_FILE.exists():
        pid = int(PID_FILE.read_text().strip())
        try:
            os.kill(pid, 0)
            click.echo(f"Monitor already running (PID {pid})")
            return
        except OSError:
            PID_FILE.unlink()

    cmd = [
        sys.executable, "-m", "localllm.cli", "monitor",
        "--port", str(port),
        "--no-open",
        "--backfill-days", str(backfill_days),
    ]

    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG_FILE, "a") as log:
        proc = subprocess.Popen(
            cmd,
            stdout=log,
            stderr=log,
            start_new_session=True,
        )

    PID_FILE.write_text(str(proc.pid))
    click.echo(f"Monitor started in background (PID {proc.pid})")
    click.echo(f"  Dashboard: http://localhost:{port}")
    click.echo(f"  Logs: {LOG_FILE}")
    click.echo(f"  Stop: localllm monitor --stop")


def stop_daemon():
    if not PID_FILE.exists():
        click.echo("Monitor is not running")
        return

    pid = int(PID_FILE.read_text().strip())
    try:
        os.kill(pid, signal.SIGTERM)
        click.echo(f"Monitor stopped (PID {pid})")
    except OSError:
        click.echo(f"Process {pid} not found (stale PID file)")
    PID_FILE.unlink(missing_ok=True)


def show_status():
    if not PID_FILE.exists():
        click.echo("Monitor: stopped")
        return

    pid = int(PID_FILE.read_text().strip())
    try:
        os.kill(pid, 0)
        running = True
    except OSError:
        running = False

    db_size = "-"
    if DEFAULT_DB_PATH.exists():
        size = DEFAULT_DB_PATH.stat().st_size
        if size > 1_000_000:
            db_size = f"{size / 1_000_000:.1f} MB"
        else:
            db_size = f"{size / 1_000:.1f} KB"

    if running:
        click.echo(f"Monitor: running (PID {pid})")
    else:
        click.echo(f"Monitor: stopped (stale PID {pid})")
    click.echo(f"  DB: {DEFAULT_DB_PATH} ({db_size})")
    click.echo(f"  Logs: {LOG_FILE}")
