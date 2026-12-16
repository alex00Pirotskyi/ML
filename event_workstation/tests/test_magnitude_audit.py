import numpy as np

from event_workstation import magnitude_audit as MA


def test_expected_magnitude_uses_only_explicit_filename_tags():
    assert MA.expected_magnitude("TAP", "alex_StrongTap_120bpm.csv") == "strong"
    assert MA.expected_magnitude("TAP", "alex_MIDTap_120bpm.csv") == "mid"
    assert MA.expected_magnitude("SWIPE", "alex_SwipeSoft_Horizontal.csv") == "soft"
    assert MA.expected_magnitude("SWIPE", "alex_TapOnMotion.csv") == "unspecified"
    assert MA.expected_magnitude("FINGER", "alex_StrongTap.csv") == "unspecified"


def test_magnitude_balance_equalizes_positive_mass_but_not_mismatched_events():
    y = np.ones(8, np.float32)
    w = np.ones(8, np.float32)
    kinds = np.array(["TAP"] * 8, object)
    magnitudes = np.array(["strong", "strong", "mid", "mid", "mid", "soft", "soft", "soft"], object)
    mismatch = np.array([False, False, False, False, False, False, False, True])
    out, report = MA.balance_positive_weights(y, w, kinds, magnitudes, mismatch)
    masses = {level: float(out[(kinds == "TAP") & (magnitudes == level) & ~mismatch].sum())
              for level in MA.MAGNITUDES}
    assert max(masses.values()) - min(masses.values()) < 1e-6
    assert out[-1] == 1.0
    assert report["TAP"]["groups"]["soft"]["mismatch_rows"] == 1
    assert report["TAP"]["status"] == "balanced"


def test_magnitude_balance_is_conservative_when_a_group_is_missing():
    y = np.ones(3, np.float32)
    w = np.array([1., 1., 4.], np.float32)
    kinds = np.array(["SWIPE"] * 3, object)
    magnitudes = np.array(["strong", "strong", "mid"], object)
    out, report = MA.balance_positive_weights(y, w, kinds, magnitudes)
    assert np.all(out >= w * .67 - 1e-6)
    assert np.all(out <= w * 1.50 + 1e-6)
    assert report["SWIPE"]["status"] == "balanced"
