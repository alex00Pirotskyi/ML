"""Sustained EMG levels use complete windows independently of two-frame peaks."""
import numpy as np
import pandas as pd
import pytest

from event_workstation import activity_replay as replay


def test_level_tracks_the_strongest_electrode_per_frame_within_one_window():
    t = np.arange(0, 2400, 20)
    pred = np.zeros((len(t), 3))
    pred[np.arange(len(t)), np.arange(len(t)) % 3] = .6
    pred[t < 800] = .1
    pred[t >= 1600] = .9
    # Only the signal in [800, 1600) contributes. No single channel dominates.
    assert replay.sustained_level(t, pred, 800) == .6
    assert replay.response(t, pred, 800) is False


@pytest.mark.parametrize("times", [
    [], [100],
    np.arange(160, 800, 20),                         # missing beginning
    np.arange(0, 660, 20),                           # last sample at 640 ms
    np.r_[np.arange(0, 400, 20), np.arange(500, 800, 20)],
    np.arange(0, 800, 80),                           # no pair within 65 ms
])
def test_level_skips_sparse_or_incomplete_windows(times):
    t = np.asarray(times)
    assert replay.sustained_level(t, np.ones((len(t), 3)), 0) is None


def test_replay_reports_peak_and_sustained_counts_separately(tmp_path, monkeypatch):
    kind = "SOFT_LONG_PRESS"
    for folder in ("CONNECTED", kind):
        (tmp_path / folder).mkdir()
        t = np.arange(0, 6800 if folder == kind else 3500, 20)
        # The third quiet window still has a valid two-frame peak.
        if folder == "CONNECTED":
            t = t[(t < 2800) | (t >= 3000)]
        df = pd.DataFrame(np.repeat(t[:, None], len(replay.psd.RAW), axis=1),
                          columns=replay.psd.RAW)
        df["Timestamp"] = t
        if folder == kind:
            df["PointerState"] = (((t >= 1400) & (t < 3300)) |
                                  ((t >= 4100) & (t < 6100))).astype(int)
        df.to_csv(tmp_path / folder / "test.csv.gz", index=False)

    def predict(n, raw, out):
        t = raw[:, 0, 0]
        out.fill(0.)
        if t[-1] < 3500:
            out[t >= 1800, 0] = .3
        else:
            out[(t >= 2400) & (t < 2440), 2] = .9
            out[(t >= 5100) & (t < 5900), 1] = .4

    header = tmp_path / "model.h"
    header.write_text("fixture")
    monkeypatch.setattr(replay.labels, "participant_fold", lambda person: 0)
    monkeypatch.setattr(replay, "compile_replay", lambda *_: predict)
    report = replay.evaluate(header, tmp_path)
    late = report["late_groups"][kind]
    assert late["windows"] == late["responses"] == late["sustained_windows"] == 2
    assert late["sustained_responses"] == 1 and late["sustained_skipped"] == 0
    assert late["median_level"] == pytest.approx(.2)
    assert report["groups"][kind]["responses"] == 0
    assert report["late_groups"]["STRONG_LONG_PRESS"]["median_level"] is None

    quiet = report["groups"]["CONNECTED"]
    assert quiet["windows"] == 3 and quiet["responses"] == 2
    assert quiet["sustained_windows"] == 2 and quiet["sustained_skipped"] == 1
    assert quiet["sustained_responses"] == 1
    assert quiet["median_level"] == pytest.approx(.15)
