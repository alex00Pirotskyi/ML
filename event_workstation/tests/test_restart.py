"""Restart only workstation servers from this checkout."""

import os
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from event_workstation import restart


def test_servers_include_manual_and_tap_launches_but_exclude_workers(monkeypatch, tmp_path):
    owner = os.geteuid()

    def proc(*args, cwd=restart.ROOT, uid=owner):
        return SimpleNamespace(
            cmdline=lambda: list(args), cwd=lambda: str(cwd), uids=lambda: SimpleNamespace(effective=uid)
        )

    manual = proc("python", "-m", "event_workstation", "--host", "0.0.0.0", "--no-auth")
    tap = proc("/env/bin/python3.12", "-u", "-m", "event_workstation", "--tap-only")
    processes = [
        manual,
        tap,
        proc("python", "-m", "event_workstation", cwd=tmp_path),
        proc("python", "-m", "event_workstation", uid=os.geteuid() + 1),
        proc("python", "-m", "event_workstation.jobs"),
        proc("python", "-m", "event_workstation.activity_v9.pipeline"),
        proc("python", "-m", "event_workstation.restart"),
        proc("python", "other.py", "-m", "event_workstation"),
        proc("sh", "-c", "python -m event_workstation"),
        proc(),
    ]
    monkeypatch.setattr(restart.psutil, "process_iter", lambda: processes)
    assert list(restart.servers()) == [manual, tap]


def test_stop_only_forces_unresponsive_servers(monkeypatch):
    normal, stubborn = Mock(), Mock()
    wait = Mock(side_effect=[([normal], [stubborn]), ([stubborn], [])])
    monkeypatch.setattr(restart.psutil, "wait_procs", wait)
    restart.stop([normal, stubborn])
    normal.terminate.assert_called_once()
    normal.kill.assert_not_called()
    stubborn.terminate.assert_called_once()
    stubborn.kill.assert_called_once()


def test_start_rejects_failed_bind(monkeypatch, tmp_path):
    monkeypatch.setattr(restart, "LOG", tmp_path / "test.log")
    child = Mock(pid=101)
    child.poll.return_value = 1
    monkeypatch.setattr(restart.subprocess, "Popen", Mock(return_value=child))
    monkeypatch.setattr(restart.psutil, "Process", Mock(return_value=Mock()))
    with pytest.raises(SystemExit, match="Startup failed"):
        restart.start(8765)
