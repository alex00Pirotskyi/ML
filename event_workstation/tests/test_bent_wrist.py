"""Bent-wrist PSD recordings are a separate challenge, never presumed quiet."""

import csv
import gzip

import numpy as np
import pytest

from event_workstation import lp_activity as lp
from event_workstation.activity_v9 import export, replay, versions


def test_bend_metrics_use_observed_time_and_break_at_gaps():
    t = np.array([0, 10, 50, 125, 140, 160, 170, 185, 220], dtype=float)
    q = np.full((len(t), 3), 25, dtype="i2")
    gap = np.zeros(len(t), bool)
    gap[5] = True
    q[5, 1] = -1
    q[6, 1:] = 24
    q[7] = 0
    result = replay.bend_metrics(t, q, gap)
    assert result == pytest.approx(
        dict(valid_ms=115, any_25=80 / 115, two_25=65 / 115, longest_two_25_ms=50)
    )
    empty = replay.bend_metrics(t, np.full_like(q, -1), gap)
    assert empty == dict(valid_ms=0, any_25=None, two_25=None, longest_two_25_ms=None)


def test_bent_wrist_fixtures_and_compiled_replay(tmp_path):
    root = versions.V12.reference
    folder = replay.ROOT / "bent_wrist_checks"
    run = export.compile_stream(root / "LP_ACTIVITY.h", tmp_path)
    checks = replay.bent_wrist_checks(run, folder)
    assert len(checks) == 9
    assert sum(row["rows"] for row in checks.values()) == 6248
    assert len({row["sha256"] for row in checks.values()}) == len(checks)
    report = lp.read_json(root / "report.json")
    assert checks == report["models"]["v12"]["bent_wrist"]
    assert checks["left_03"]["valid_ms"] < 2000
    assert checks["left_01"]["longest_two_25_ms"] > 11000
    manifest = lp.read_json(root / "manifest.json")
    shas = {r[manifest["columns"].index("sha")] for r in manifest["records"]}
    for key, entry in checks.items():
        assert entry["sha256"] not in shas
        with gzip.open(folder / (key + ".csv.gz"), "rt") as f:
            data = csv.DictReader(f)
            assert not {"User", "Timestamp", "WallClockTimeUs", "deviceId"}.intersection(data.fieldnames)
            rows = list(data)
            assert len(rows) == entry["rows"]
            assert int(rows[0]["MonotonicTimeUs"]) == 0
            assert all(float(r["PointerState"]) == float(r["TriggerPressure"]) == 0 for r in rows)
            assert all(int(r["SampleIndex"]) == i for i, r in enumerate(rows))
