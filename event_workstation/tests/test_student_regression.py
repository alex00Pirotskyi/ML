import numpy as np

from event_workstation import student as S
from event_workstation import tap_score_v2 as V
from event_workstation.engine import State, atomic_json


def _event(at, event_id=1, human=1):
    return {
        "id": event_id, "sha": "a" * 64, "kind": "TAP", "subtype": "tap",
        "role": "contact", "source": "human", "beat": "", "anchor": 1,
        "seed": -1, "auto": -1, "human": human, "human_at": at, "at": at,
        "audit": 0,
    }


def test_peak_anchor_moves_from_shoulder_to_measured_acc_maximum():
    t = np.arange(120, dtype=np.float64) * S.RUN_MS + 1200.0
    ex = np.zeros((len(t), 3), dtype=np.float64)
    ex[49:54, 0] = [1.75, 1.85, 2.0, 1.9, 1.8]
    peak, axis, start, end, strength = S.peak_centered_bounds(
        t, {"ex": ex}, float(t[49])
    )
    assert peak == 51
    assert axis == 0
    assert start == t[49]
    assert end == t[53]
    assert strength == 2.0


def test_human_yes_anchor_becomes_one_point_zero_temporal_core():
    t = np.arange(160, dtype=np.float64) * S.RUN_MS + 1200.0
    ex = np.zeros((len(t), 3), dtype=np.float64)
    ex[49:54, 0] = [1.75, 1.85, 2.0, 1.9, 1.8]
    p = {"ex": ex, "exE": np.zeros((len(t), 3, 5), dtype=np.float64)}
    signals = {"ptr": np.zeros(len(t), dtype=np.int8)}
    event = _event(float(t[49]))
    diagnostics = []

    y, weight, usable, omitted = S.make_targets(
        t, [event], "TAP", signals, p, diagnostics=diagnostics
    )

    assert usable == 1
    assert omitted == 0
    assert np.all(y[49:54] == 1.0)
    assert np.any((y[45:49] > 0.0) & (y[45:49] < 1.0))
    assert np.any((y[54:60] > 0.0) & (y[54:60] < 1.0))
    assert diagnostics[0]["peak_at"] == float(t[51])
    assert diagnostics[0]["core_rows"] == 5
    assert diagnostics[0]["usable"] is True
    assert np.all(weight[49:54] >= 1.0)


def test_untrainable_gapped_core_does_not_leave_positive_taper_rows():
    t = np.arange(160, dtype=np.float64) * S.RUN_MS + 1200.0
    t[51:] += 10.0  # A missing-run-sized gap splits the measured core.
    ex = np.zeros((len(t), 3), dtype=np.float64)
    ex[49:54, 0] = [1.75, 1.85, 2.0, 1.9, 1.8]
    p = {"ex": ex, "exE": np.zeros((len(t), 3, 5), dtype=np.float64)}
    signals = {"ptr": np.zeros(len(t), dtype=np.int8)}

    y, weight, usable, omitted = S.make_targets(
        t, [_event(float(t[49]))], "TAP", signals, p
    )

    assert usable == 0
    assert omitted == 1
    assert not np.any(y > 0), "do not train on tapered fragments without a valid 4-sample core"
    assert np.all(weight[y < 0] == 0)


def test_firmware_peak_metric_uses_q20_mean_of_four_not_four_independent_thresholds():
    t = np.arange(4, dtype=np.float64) * S.RUN_MS + 1200.0
    assert S.robust_peak(t, np.array([1.0, 1.0, 1.0, 0.8]), float(t[0]))
    assert not S.robust_peak(t, np.array([0.8, 0.8, 0.8, 0.8]), float(t[0]))

    gap_t = t.copy()
    gap_t[2] += 10.0
    assert not S.robust_peak(gap_t, np.ones(4), float(t[0]))


def test_v2_anchor_reviews_map_to_distinct_event_identities():
    t = np.arange(50, dtype=np.float64) * S.RUN_MS
    events = [
        _event(float(t[10]), event_id=1, human=None),
        _event(float(t[19]), event_id=2, human=None),
    ]
    reviews = [
        {"seq": 1, "session_id": "b" * 32, "lo": 10, "hi": 10, "decision": 1},
        {"seq": 2, "session_id": "b" * 32, "lo": 19, "hi": 19, "decision": 0},
    ]
    merged = S._merge_v2_anchor_reviews(events, reviews, t, "TAP", "a" * 64)
    assert len(merged) == 2
    assert merged[0]["human"] == 1
    assert merged[1]["human"] == 0
    assert merged[0]["human_at"] == float(t[10])
    assert merged[1]["human_at"] == float(t[19])


def test_second_close_anchor_is_not_merged_into_first_event():
    t = np.arange(50, dtype=np.float64) * S.RUN_MS
    events = [_event(float(t[10]), event_id=1, human=None)]
    reviews = [
        {"seq": 1, "session_id": "b" * 32, "lo": 10, "hi": 10, "decision": 1},
        {"seq": 2, "session_id": "b" * 32, "lo": 19, "hi": 19, "decision": 1},
    ]
    merged = S._merge_v2_anchor_reviews(events, reviews, t, "TAP", "a" * 64)
    assert len(merged) == 2
    assert merged[0]["human_at"] == float(t[10])
    assert merged[1]["human_at"] == float(t[19])
    assert merged[1]["id"].startswith("tap-score-v2:")


def test_regression_gate_does_not_require_manual_not_tap(tmp_path):
    st = State(tmp_path)
    sid = V.create_session(st, "Regression anchors")["id"]
    run = "20261215-123456-abcdef123456"
    tap_sha = "a" * 64
    swipe_sha = "b" * 64
    data = {
        "policy": V.POLICY,
        "run": run,
        "session_id": sid,
        "review_revision": 0,
        "recordings": [
            {"sha": tap_sha, "fold": 1, "kind": "TAP", "rows": 100},
            {"sha": swipe_sha, "fold": 2, "kind": "SWIPE", "rows": 100},
            {"sha": "c" * 64, "fold": 3, "kind": "FINGER", "rows": 100},
        ],
    }
    folder = V.root(st) / "runs" / run
    folder.mkdir(parents=True)
    atomic_json(folder / "manifest.json", data)
    atomic_json(V.root(st) / "latest.json", {"run": run})

    V.save_review(st, sid, run, tap_sha, 100, 10, 10, 1, [10, 10], "tap-anchor-0001")
    V.save_review(st, sid, run, swipe_sha, 100, 20, 20, 1, [20, 20], "swipe-anchor-0002")

    data["review_revision"] = V.review_revision(st, sid)
    atomic_json(folder / "manifest.json", data)
    gate = V.regression_training_gate(st, sid)

    assert gate["tap_source_decisions"] == 1
    assert gate["swipe_tap_decisions"] == 1
    assert gate["not_tap_decisions"] == 0
    assert gate["manual_not_tap_required"] is False
    assert gate["hard_negative_kinds"] == ["FINGER"]


def test_review_diagnostics_show_counts_even_when_scores_are_stale(tmp_path):
    st = State(tmp_path)
    sid = V.create_session(st, "Visible training blockers")["id"]
    run = "20261215-123456-abcdef123456"
    tap_sha = "a" * 64
    swipe_sha = "b" * 64
    data = {
        "policy": V.POLICY,
        "run": run,
        "session_id": sid,
        "review_revision": 0,
        "recordings": [
            {"sha": tap_sha, "fold": 1, "kind": "TAP", "rows": 100},
            {"sha": swipe_sha, "fold": 2, "kind": "SWIPE", "rows": 100},
            {"sha": "c" * 64, "fold": 3, "kind": "FINGER", "rows": 100},
        ],
    }
    folder = V.root(st) / "runs" / run
    folder.mkdir(parents=True)
    atomic_json(folder / "manifest.json", data)
    atomic_json(V.root(st) / "latest.json", {"run": run})

    V.save_review(st, sid, run, tap_sha, 100, 10, 10, 1, [10, 10], "tap-anchor-0001")
    V.save_review(st, sid, run, swipe_sha, 100, 20, 20, 1, [20, 20], "swipe-anchor-0002")

    stale = V.review_diagnostics(st, sid)
    assert stale["decisions"] == 2
    assert stale["tap_yes"] == 1
    assert stale["swipe_yes"] == 1
    assert stale["scores_stale"] is True
    assert stale["ready"] is False
    assert any("stale" in blocker.lower() for blocker in stale["blockers"])

    data["review_revision"] = V.review_revision(st, sid)
    atomic_json(folder / "manifest.json", data)
    fresh = V.review_diagnostics(st, sid)
    assert fresh["scores_stale"] is False
    assert fresh["ready"] is True
    assert fresh["blockers"] == []
