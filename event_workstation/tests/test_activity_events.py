"""Boundary tests for V7 training and the fixed V6 release simulation."""
import numpy as np

from event_workstation import activity_events as events, activity_training as trainer


def test_quantized_guard_firm_and_gradual_paths():
    # The guard covers indices 3..15. Six supporting updates are insufficient.
    pair = np.full(80, 24)
    pair[3:9] = 25
    assert events.first_release(pair, pair) == (15, "guard")
    pair[9] = 25
    assert events.first_release(pair, pair) == (37, "gradual")
    pair[:] = 60
    pair[30:33] = 29
    pair[33] = 30
    pair[34:] = 29
    assert events.first_release(pair, pair) == (37, "firm drop")
    pair[30:] = 10
    assert events.first_release(pair, pair) == (33, "quiet")
    assert events.first_release(pair[:25], pair[:25]) == (None, "unobserved")


def test_quantized_replay_keeps_first_release_short_followup_and_stale_ticks():
    t = np.arange(0, 6001, 20.)
    scores = np.ones((len(t), 3), np.float32)
    scores[(t >= 1800) & (t <= 1900)] = .1099  # truncate to 10, never round
    scores[t >= 4700] = 0.
    scores[:, 2] = 0.
    keep = (t < 2050) | (t > 2200)
    presses = [(1400, 2500), (2800, 3600), (3900, 4600)]
    data = list(events.replay(t[keep], scores[keep], presses, t[-1]))
    assert data[0] == dict(reason="quiet", delay_ms=-680., stale=True)
    assert data[1] == dict(reason="unobserved", delay_ms=None, stale=False)
    assert data[2] == dict(reason="quiet", delay_ms=120., stale=False)
    result = events.report({"MID_LONG_PRESS": data})
    all_trials = result["groups"]["MID_STRONG"]
    assert (all_trials["early"], all_trials["in_window"], all_trials["unobserved"]) == (1, 1, 1)
    assert result["clean"]["MID_STRONG"]["trials"] == 2
    assert all_trials["median_ms"] == all_trials["p90_ms"] == 120.


def test_inclusive_edges_and_missing_release():
    stats = events.summary([dict(delay_ms=d, reason="test") for d in [-301, -300, 400, 401, None]])
    assert (stats["early"], stats["in_window"], stats["late"], stats["unobserved"]) == (1, 2, 1, 1)
    assert stats["timed"] == 3 and stats["median_ms"] == 400
    assert stats["strict"] == 1
    assert events.summary([])["median_ms"] is None


def test_drag_holds_and_returns_are_weighted_only_on_known_channels():
    t = np.arange(7) * 40.
    y = np.full((7, 3), .3)
    y[5:] = 0.
    w = np.ones_like(y)
    w[:, 2] = 0
    rec = np.zeros(len(y), int)
    held, returned = trainer.phase_masks(y, w, rec, t, np.array(["DRAG_AND_DROP"]))
    weights = trainer.phase_weights(held, returned)
    assert weights[4].tolist() == [3, 3, 1]
    assert weights[5].tolist() == [4, 4, 1]
    assert not trainer.phase_masks(y, w, rec, t, np.array(["SWIPE"]))[1].any()
