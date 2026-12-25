"""Update the running workstation for one Linux checkout, including manually launched servers."""

import argparse
import fcntl
import os
import re
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "logs" / "workstation.log"


def server_command(args):
    """Match a Python module launch, never a trainer, shell or text in a command argument."""
    if not args or not re.fullmatch(r"python(?:\d+(?:\.\d+)*)?", Path(args[0]).name):
        return False
    args = args[1:]
    while args and re.fullmatch(r"-[BuOEs]+", args[0]):
        args = args[1:]
    return args[:2] == ["-m", "event_workstation"]


def servers():
    for process in psutil.process_iter():
        with suppress(psutil.NoSuchProcess, psutil.AccessDenied):
            if (
                server_command(process.cmdline())
                and process.uids().effective == os.geteuid()
                and Path(process.cwd()).resolve() == ROOT
            ):
                yield process


def stop(processes):
    for process in processes:
        print(f"Stopping workstation PID {process.pid}", flush=True)
        with suppress(psutil.NoSuchProcess):
            process.terminate()
    _, pending = psutil.wait_procs(processes, timeout=10)
    for process in pending:
        with suppress(psutil.NoSuchProcess):
            process.kill()
    _, pending = psutil.wait_procs(pending, timeout=3)
    if pending:
        raise SystemExit(f"Failed to stop workstation PIDs {[p.pid for p in pending]}")


def show_links(lines):
    """Put network links first and keep a remote user off the client's loopback."""
    page = "muscle-activity/v11.1"
    local = warning = None
    network = False
    for line in lines:
        if line.startswith("Network address"):
            network = True
            print(line.rstrip().replace("Network address", "Open from another computer", 1) + page)
        elif line.startswith("Browser on this machine"):
            local = line.rstrip().split()[-1] + page
        elif line.startswith("Open access."):
            warning = line.rstrip()
    remote = os.environ.get("SSH_CONNECTION") or os.environ.get("SSH_CLIENT")
    if local and not (network and remote):
        print(f"On this server only  {local}")
    if warning:
        print(warning)


def start(port):
    # Check ownership of the listener before announcing success. An unrelated
    # service on the same port must never be stopped or mistaken for this one.
    with LOG.open("a") as log:
        offset = log.tell()
        child = subprocess.Popen(
            [sys.executable, "-u", "-m", "event_workstation", "--port", str(port)],
            cwd=ROOT,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    proc = psutil.Process(child.pid)
    # psutil renamed Process.connections in 6.0. Older 5.9 installs are supported.
    connections = proc.net_connections if hasattr(proc, "net_connections") else proc.connections
    deadline = time.monotonic() + 90
    while child.poll() is None:
        with suppress(psutil.NoSuchProcess):
            if any(
                c.status == psutil.CONN_LISTEN and c.laddr.port == port for c in connections(kind="tcp")
            ):
                print(f"Workstation ready on port {port} (PID {child.pid}). Log: {LOG}")
                with LOG.open(errors="replace") as log:
                    log.seek(offset)
                    show_links(log)
                return
        if time.monotonic() >= deadline:
            stop([proc])
            raise SystemExit(f"Startup timed out. Check {LOG}")
        time.sleep(0.25)
    with LOG.open(errors="replace") as log:
        log.seek(offset)
        print(log.read()[-2000:], file=sys.stderr)
    raise SystemExit(f"Startup failed. Check {LOG} and run ss -ltnp 'sport = :{port}'")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--stop", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("Invalid port")
    LOG.parent.mkdir(exist_ok=True)
    with LOG.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        stop(list(servers()))
        if not args.stop:
            start(args.port)


if __name__ == "__main__":
    main()
