"""Exercise synthetic transitions independently of fitted model scores."""
import numpy as np
import pandas as pd
import pytest

from event_workstation import activity_contact_replay as replay


def _write(root, kind, name, start):
    path = root / kind / (name + ".csv.gz")
    path.parent.mkdir(exist_ok=True)
    t = [0, 100, 250, 270, 1000, 1020, 1130]
    rows = np.repeat((start + np.arange(len(t)))[:, None], len(replay.psd.RAW), axis=1)
    df = pd.DataFrame(rows, columns=replay.psd.RAW)
    df["Timestamp"] = t
    df.to_csv(path, index=False)
    return path


def test_matched_splices_exclude_development_duplicates_and_keep_all_table(tmp_path, monkeypatch):
    header = tmp_path / "test.h"
    header.write_text("test")
    _write(tmp_path, "CONNECTED", "alice_Horizontal_A", 10)
    _write(tmp_path, "CONNECTED", "bob_Horizontal_A", 20)
    _write(tmp_path, "CONNECTED", "bob_Vertical_A", 30)
    duplicate = _write(tmp_path, "DISCONNECTED", "alice_Vertical_A", 40)
    duplicate.with_name("bob_Horizontal_copy.csv.gz").write_bytes(duplicate.read_bytes())
    _write(tmp_path, "DISCONNECTED", "bob_Vertical_A", 50)
    _write(tmp_path, "TABLE", "alice_Reverse_A", 60)
    _write(tmp_path, "TABLE", "carol_Reverse_A", 70)
    monkeypatch.setattr(replay.labels, "participant_fold", lambda p: 0 if p == "bob" else 1)
    preambles = []

    def mock(n, raw, scores):
        assert n == 14 and raw.dtype == np.uint16
        preambles.append((int(raw[0, 0, 0]), int(raw[7, 0, 0])))
        scores[:7] = 1.  # The prelude must not appear in the metrics.
        scores[7:] = 0.
        scores[7, 0] = .9
        scores[9:11, 0] = .8
        scores[11, 1] = .85
        scores[12:14, 2] = .85  # First pair alternates electrodes, second spans a gap.

    monkeypatch.setattr(replay, "compile_replay", lambda *_: mock)
    groups = replay.evaluate_contact(header, tmp_path)["groups"]
    assert preambles == [(30, 50), (10, 60), (10, 70)]
    off = groups["DISCONNECTED"]
    assert off["recordings"] == off["matched_person_orientation"] == 1
    assert off["worst_first_250ms"] == pytest.approx(.9)
    assert off["after_250ms"]["frames"] == 5
    assert off["after_250ms"]["two_frame_hot_recordings"] == 1
    assert off["after_1s"]["frames"] == 3
    assert off["after_1s"]["median_max"] == pytest.approx(.85)
    assert off["after_1s"]["pct_at_least_080"] == 100.
    assert off["after_1s"]["two_frame_hot_recordings"] == 0
    assert groups["TABLE"]["matched_person_only"] == groups["TABLE"]["unmatched_person"] == 1
    assert replay.evaluate_contact(header, tmp_path, "dev")["groups"]["DISCONNECTED"]["recordings"] == 1
    assert replay.evaluate_contact(header, tmp_path, "all")["groups"]["DISCONNECTED"]["recordings"] == 2


def test_contact_replay_missing_prelude_or_unknown_split(tmp_path, monkeypatch):
    _write(tmp_path, "TABLE", "carol_Horizontal_A", 100)
    monkeypatch.setattr(replay, "compile_replay", lambda *_: None)
    with pytest.raises(ValueError, match="CONNECTED prelude"):
        replay.evaluate_contact(tmp_path / "no.h", tmp_path)
    with pytest.raises(ValueError, match="Expected one of"):
        replay.evaluate_contact(tmp_path / "no.h", tmp_path, "unknown")
