"""Signal tap labels (claude_labeling/tap_signal.py): per-axis / per-zone conditions, the repaired pointer and the
no-unknown labels, on synthetic recordings with known taps."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "claude_labeling"))
import tap_signal as TS  # noqa: E402


def jolt(t, t0, height, width_ms=25.0, zones=(1.0, 1.0, 1.0, 1.0, 1.0)):
    """linear ACC power of a contact jolt at t0: broadband over zones 1-5 (an impact), all three axes"""
    g = np.exp(-0.5 * ((t - t0) / width_ms) ** 2)
    return height * g[:, None] * np.asarray(zones)[None, :]


def recording(taps, presses, dur_ms=9000.0, dt=8.0, beat_ms=1000.0, seed=0, release=True):
    rng = np.random.default_rng(seed)
    t = np.arange(0.0, dur_ms, dt)
    n = len(t)
    acc = np.zeros((n, 3, 6)) + rng.uniform(2, 6, (n, 3, 6))          # rest power ~ a few codes
    for t0, h in taps:
        for a, scale in enumerate((1.0, 0.5, 0.3)):
            acc[:, a, 1:] += jolt(t, t0, h * scale)
    if release:                                                        # a weaker, slower release after each press
        for d, u in presses:
            for a in range(3):
                acc[:, a, 1:] += jolt(t, u + 30.0, 40.0, 60.0, zones=(1.0, 0.3, 0.1, 0.1, 1.0))
    ptr = np.zeros(n, np.int8)
    for d, u in presses:
        ptr[(t >= d) & (t <= u)] = 1
    met = np.zeros(n, np.int8)
    for b in np.arange(500.0, dur_ms, beat_ms):
        met[np.argmin(np.abs(t - b))] = 1
    emg = np.full((n, 3, 5), 500.0)
    return dict(ts=(t + 1e12).astype(np.int64), t=t, acc=acc, emg=emg, wl=np.zeros((n, 3)), ptr=ptr, met=met, n=n)


def taps_of(J):
    return np.sort(J.t[J.y == 1].to_numpy(float))


def test_single_taps_top_block_and_release_is_not_a_tap():
    tt = np.arange(1000.0, 8001.0, 1000.0)
    s = recording([(x, 5000.0) for x in tt], [(x - 20, x + 110) for x in tt])
    for preset in ("legacy", "hybrid"):
        y, J, q = TS.label(s, "TAP", "p_MidTap_Horizontal_Default_60bpm_x.csv.gz", preset)
        got = taps_of(J)
        assert len(got) == len(tt) and np.all(np.abs(got - tt) <= 10)
        for x in tt:                                                   # taught from <= 10 ms before the peak, never the start
            rows = np.flatnonzero((y == 1) & (np.abs(s["t"] - x) < 200))
            assert s["t"][rows].min() >= x - 10 - 8 - 1e-9 and s["t"][rows].max() <= x + 50 + 8 + 1e-9   # peak +-1 row
        assert q["tier"] == "clean" and q["n_contact"] == len(tt)
        rel = (s["t"] > tt[2] + 120) & (s["t"] < tt[2] + 260)          # the release jolt of a tap
        if preset == "legacy":                                         # no unknown rows; the release is "not a tap"
            assert set(np.unique(y)) <= {0, 1} and (y[rel] == 0).all()
        else:                                                          # hybrid: around the tap the rows stay out
            assert (y[rel] == -1).all() and (y[(s["t"] > tt[2] + 400) & (s["t"] < tt[2] + 600)] == 0).all()


def test_merged_double_tap_is_split():
    firsts = np.arange(1000.0, 8001.0, 1500.0)
    taps = [(x, 5000.0) for x in firsts] + [(x + 230, 4000.0) for x in firsts]
    s = recording(taps, [(x - 20, x + 330) for x in firsts], beat_ms=1500.0)          # one press per pair
    y, J, q = TS.label(s, "TAP", "p_DoubleTaps_Vertical_Default_40bpm_x.csv.gz")
    got = taps_of(J)
    want = np.sort([x for x, _ in taps])
    assert len(got) == len(want) and np.all(np.abs(got - want) <= 10)
    assert q["n_second"] == len(firsts)


def test_late_pointer_and_missed_press():
    tt = np.arange(1000.0, 8001.0, 1000.0)
    presses = [(x + 50, x + 170) for x in tt]                          # the pointer 70 ms late ...
    del presses[3]                                                      # ... and one tap not seen at all
    s = recording([(x, 5000.0) for x in tt], presses)
    y, J, q = TS.label(s, "TAP", "p_MidTap_Horizontal_Default_60bpm_x.csv.gz")
    got = taps_of(J)
    assert len(got) == len(tt) and np.all(np.abs(got - tt) <= 10)
    assert q["n_recovered"] == 1


def test_negative_folder_is_all_not_a_tap():
    tt = np.arange(1000.0, 8001.0, 1000.0)
    s = recording([(x, 5000.0) for x in tt], [])
    y, J, q = TS.label(s, "FINGER", "p_Fist&Stretch_Horizontal_Default_60bpm_x.csv.gz")
    assert (y == 0).all() and q["tier"] == "negative"


def test_recording_without_jolts_is_left_out():
    tt = np.arange(1000.0, 8001.0, 1000.0)
    s = recording([], [(x, x + 120) for x in tt], release=False)
    y, J, q = TS.label(s, "TAP", "p_MidTap_Horizontal_Default_60bpm_x.csv.gz")
    assert q["tier"] == "broken" and (y == -1).all()


def test_golden_teaches_no_real_tap_as_not_a_tap():
    """golden (TAP_GOLDEN_RECIPE.md): a weak press is a tap; a press with no jolt, and a jolt with the muscle burst
    under no press, are left out; so are the rows just around each taught block. legacy teaches them all 0."""
    tt = np.arange(1000.0, 8001.0, 1000.0)
    presses = [(x - 20, x + 110) for x in tt]
    s = recording([(x, 5000.0) for x in tt if x != 6000.0] + [(4400.0, 5000.0)], presses)   # 6000: a press, no jolt
    s["emg"][np.abs(s["t"] - 4400.0) <= 50, 0, :] += 4000.0      # 4400: a jolt under no press, EMG ch1 +4 dB
    s["acc"][np.abs(s["t"] - 3000.0) < 80, :, 3:5] = 3.0          # 3000: its jolt fails the contact gate (weak)
    t = s["t"]; name = "p_MidTap_Horizontal_Default_60bpm_x.csv.gz"
    yl, Jl, ql = TS.label(s, "TAP", name, "legacy")
    yg, Jg, qg = TS.label(s, "TAP", name, "golden")
    win = lambda a, b: (t >= a) & (t <= b)
    assert set(np.unique(yl)) <= {0, 1} and ql["n_weak"] == 1 and ql["no_jolt"] == 1
    assert (yl[win(2900, 3150)] == 0).all() and (yg[win(2980, 3060)] == 1).any()           # weak press: a tap
    assert (yl[win(5880, 6260)] == 0).all() and (yg[win(5984 - 100, 6104 + 150)] == -1).all()   # no jolt: out
    assert yg[win(5984 - 108, 5984 - 101)].max() == 0 and yg[win(6104 + 151, 6104 + 158)].max() == 0  # (pointer rows)
    assert (yl[win(4300, 4550)] == 0).all() and (yg[win(4400 - 100, 4400 + 150)] == -1).all()   # burst, no press
    assert qg["nojolt_left_out"] == 1 and qg["sig_left_out"] == 1
    for x in (1000.0, 2000.0, 7000.0):                             # around a taught block: 60 ms before, 120 after
        blk = np.flatnonzero((yg == 1) & win(x - 60, x + 100)); a, b = t[blk[0]], t[blk[-1]]
        assert (yg[(t >= a - 60) & (t < a)] == -1).all() and (yg[(t > b) & (t <= b + 120)] == -1).all()
        assert (yg[(t > b + 128) & (t <= b + 400)] == 0).all() and (yg[(t >= a - 300) & (t < a - 68)] == 0).all()
    assert ((yl == 1) <= (yg == 1)).all()                          # every legacy tap row is a golden tap row
    yn, _, qn = TS.label(s, "FINGER", "p_Fist&Stretch_Horizontal_Default_60bpm_x.csv.gz", "golden")
    assert (yn == 0).all() and qn["tier"] == "negative"


def test_pressed_teaches_pressed_taps_and_keeps_the_tap_like_jolts_as_not_a_tap():
    """pressed (TAP_VERIFIED_LABELS.md): golden's press-backed changes only - a weak press is a tap, a press with no
    jolt is left out - while the jolt with the muscle burst under no press and the rows around each tap stay 0"""
    tt = np.arange(1000.0, 8001.0, 1000.0)
    presses = [(x - 20, x + 110) for x in tt]
    s = recording([(x, 5000.0) for x in tt if x != 6000.0] + [(4400.0, 5000.0)], presses)   # 6000: a press, no jolt
    s["emg"][np.abs(s["t"] - 4400.0) <= 50, 0, :] += 4000.0      # 4400: a jolt under no press, EMG ch1 +4 dB
    s["acc"][np.abs(s["t"] - 3000.0) < 80, :, 3:5] = 3.0          # 3000: its jolt fails the contact gate (weak)
    t = s["t"]; name = "p_MidTap_Horizontal_Default_60bpm_x.csv.gz"
    win = lambda a, b: (t >= a) & (t <= b)
    yp, _, qp = TS.label(s, "TAP", name, "pressed")
    yg, _, _ = TS.label(s, "TAP", name, "golden")
    yl, _, _ = TS.label(s, "TAP", name, "legacy")
    assert (yp[win(2980, 3060)] == 1).any() and (yp[win(5984 - 100, 6104 + 150)] == -1).all()   # as golden
    assert (yp[win(4300, 4550)] == 0).all() and (yg[win(4300, 4550)] == -1).all()            # golden leaves it out
    assert qp["nojolt_left_out"] == 1 and qp["sig_left_out"] == 0
    blk = np.flatnonzero((yp == 1) & win(940, 1100)); a, b = t[blk[0]], t[blk[-1]]
    assert (yp[(t >= a - 60) & (t < a)] == 0).all() and (yp[(t > b) & (t <= b + 120)] == 0).all()   # edges stay 0
    assert ((yl == 1) <= (yp == 1)).all() and np.array_equal(yp == 1, yg == 1)     # golden's taps, legacy's plus weak
    assert not TS.needs_teacher("pressed") and TS.needs_teacher("verified")
    yw, _, qw = TS.label(s, "TAP", name, "pressed_wide")              # the wider taught block: the same taps, longer
    assert qw["taps"] == qp["taps"] and ((yp == 1) <= (yw == 1)).all() and (yw == 1).sum() > (yp == 1).sum()
    assert np.array_equal(yw == -1, yp == -1)


def test_confident_teaches_only_taps_the_teacher_backs_too():
    """confident: a tap needs the tap teacher's vote as well; a pressed tap (crisp or weak) it does not back is left
    out (-100..+150 ms), neither a tap nor "not a tap"; the rest is pressed's labels"""
    tt = np.arange(1000.0, 8001.0, 1000.0)
    s = recording([(x, 5000.0) for x in tt], [(x - 20, x + 110) for x in tt])
    s["acc"][np.abs(s["t"] - 3000.0) < 80, :, 3:5] = 3.0          # 3000: a weak press
    t = s["t"]; name = "p_MidTap_Horizontal_Default_60bpm_x.csv.gz"
    win = lambda a, b: (t >= a) & (t <= b)
    teacher = np.full(int(t[-1] // 10) + 1, 0.99)
    for x in (5000.0, 3000.0):                                      # the teacher does not see a tap at 5000 / 3000
        teacher[int((x - 100) // 10):int((x + 100) // 10) + 1] = 0.1
    yp, _, qp = TS.label(s, "TAP", name, "pressed")
    yc, Jc, qc = TS.label(s, "TAP", name, "confident", teacher=teacher)
    assert qc["n_unconfirmed"] == 2 and qc["taps"] == qp["taps"] - 2
    for x in (5000.0, 3000.0):
        assert (yc[win(x - 80, x + 120)] == -1).all() and (yp[win(x - 10, x + 40)] == 1).any()
    assert np.array_equal(yc[win(0, 2500)], yp[win(0, 2500)]) and ((yc == 1) <= (yp == 1)).all()
    assert set(Jc.role) >= {"contact", "unconfirmed"} and TS.needs_teacher("confident")
    with pytest.raises(ValueError):
        TS.label(s, "TAP", name, "confident")
    yt, _, qt = TS.label(s, "TAP", name, "tight", teacher=teacher)  # the same taps, a shorter taught block
    assert qt["taps"] == qc["taps"] and ((yt == 1) <= (yc == 1)).all() and (yt == 1).sum() < (yc == 1).sum()
    assert np.array_equal(yt == -1, yc == -1) and TS.needs_teacher("tight")


def test_tap_like_jolts_against_the_beat_and_verify():
    """a tap-like jolt (contact gate + EMG ch1 burst) under no press: on an empty beat it is a tap when the tap
    teacher agrees (verify, two votes), off the beat it stays "not a tap" whatever the teacher says; a strict one on
    the beat is recovered by the rhythm alone, as before; legacy teaches the others 0 and marks where they sit"""
    tt = np.arange(1000.0, 12001.0, 1000.0)
    presses = [(x - 20, x + 110) for x in tt if x != 6000.0]
    s = recording([(x, 5000.0) for x in tt if x != 6000.0] + [(6000.0, 80.0), (9400.0, 80.0)], presses, dur_ms=13000.0)
    for x in (6000.0, 9400.0):
        s["emg"][np.abs(s["t"] - x) <= 50, 0, :] += 4000.0
    t = s["t"]; name = "p_MidTap_Horizontal_Default_60bpm_x.csv.gz"
    win = lambda a, b: (t >= a) & (t <= b)
    teacher = np.zeros(int(t[-1] // 10) + 1)
    for x in (6000.0, 9400.0):                                     # the teacher calls both of them taps
        teacher[int((x - 40) // 10):int((x + 40) // 10) + 1] = 0.99
    yl, Jl, ql = TS.label(s, "TAP", name, "legacy")
    assert ql["steady"] and ql["like_on_empty"] == 1 and ql["like_off"] == 1 and ql["n_verified"] == 0
    beat_at = lambda x: Jl.beat.iloc[int(np.argmin(np.abs(Jl.t.to_numpy() - x)))]
    assert beat_at(6000.0) == "on_empty" and beat_at(9400.0) == "off" and beat_at(3000.0) == ""
    assert (yl[win(5900, 6100)] == 0).all() and (yl[win(9300, 9500)] == 0).all()
    verify = dict(TS.PRESETS["legacy"], verify=True)
    yv, Jv, qv = TS.label(s, "TAP", name, verify, teacher=teacher)
    assert qv["n_verified"] == 1 and (yv[win(5950, 6050)] == 1).any() and (yv[win(9300, 9500)] == 0).all()
    assert ((yl == 1) <= (yv == 1)).all() and qv["tier"] == "repaired"
    low = teacher.copy(); low[int(5940 // 10):int(6060 // 10) + 1] = 0.2          # the teacher says no: no tap
    y0, _, q0 = TS.label(s, "TAP", name, verify, teacher=low)
    assert q0["n_verified"] == 0 and np.array_equal(y0, yl)
    with pytest.raises(ValueError):                                # verify cannot run without the teacher
        TS.label(s, "TAP", name, verify)
    assert TS.needs_teacher(verify) and not TS.needs_teacher("legacy") and not TS.needs_teacher("golden")


def test_signal_conditions_are_per_axis():
    """the gate reads one axis' own zones: a jolt whose zones 3-4 are missing (movement) is not a crisp contact"""
    tt = np.arange(1000.0, 8001.0, 1000.0)
    s = recording([(x, 5000.0) for x in tt], [(x - 20, x + 110) for x in tt], release=False)
    for x in tt:                                                       # remove the impact band from every axis
        m = np.abs(s["t"] - x) < 80
        s["acc"][m, :, 3:5] = 3.0
    y, J, q = TS.label(s, "TAP", "p_MidTap_Horizontal_Default_60bpm_x.csv.gz")
    assert q["n_contact"] == 0 and q["n_weak"] == len(tt)
