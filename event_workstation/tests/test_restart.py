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


def test_remote_start_shows_current_network_link_without_loopback(monkeypatch, capsys):
    monkeypatch.setenv("SSH_CONNECTION", "192.0.2.9 12345 192.0.2.1 22")
    restart.show_links([
        "Browser on this machine  http://127.0.0.1:8767/\n",
        "Network address (eth0)  http://192.0.2.1:8767/\n",
        "Keep the tunnel open, then visit http://127.0.0.1:8767/ on Windows.\n",
        "Open access. Anyone who can reach this port can run training.\n",
    ])
    lines = capsys.readouterr().out.splitlines()
    assert lines == [
        "Open from another computer (eth0)  http://192.0.2.1:8767/muscle-activity/v11.1",
        "Open access. Anyone who can reach this port can run training.",
    ]


@pytest.mark.parametrize("ssh", [True, False])
def test_start_without_network_address_labels_local_link(monkeypatch, capsys, ssh):
    monkeypatch.delenv("SSH_CLIENT", raising=False)
    monkeypatch.setenv("SSH_CONNECTION", "remote" if ssh else "")
    restart.show_links(["Browser on this machine  http://127.0.0.1:8765/\n"])
    assert capsys.readouterr().out.strip() == "On this server only  http://127.0.0.1:8765/muscle-activity/v11.1"
