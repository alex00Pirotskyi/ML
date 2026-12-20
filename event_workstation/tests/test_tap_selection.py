"""Real firmware replay and development-only TAP selection."""
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from event_workstation import student as S, tap_selection as R


def test_packed_replay_matches_firmware_at_gaps_boundaries_and_second_taps():
    rng = np.random.default_rng(39)
    timeline = R.Timeline()
    predictions, expected, measured = [], [], []
    for k in range(12):
        t = np.arange(300, dtype=float)*4.4 + 1000
        t[150:] += 20
        p = rng.random(len(t))
        p[:12] = 1.              # warmup
        p[30:34] = .85           # exact primary threshold
        p[34:46] = 0.
        p[46:50] = .70           # rearmed secondary threshold
        p[140:148] = p[152:160] = 0.
        p[148:152] = 1.          # two + two across a gap must not fire
        p[-2:] = 1.
        idx = timeline.add(t, np.zeros(len(t)), dict(kind="FINGER", subtype="finger"), [])
        predictions.extend(p[idx])
        measured.extend(t[idx] + k*10000)
        expected.extend(S.replay(t,p) + k*10000)
    timeline.seal()
    assert t[33] in expected and t[49] in expected and t[151] not in expected
    result = timeline.clicks(np.asarray(predictions))
    assert np.array_equal(np.asarray(measured)[result], expected)
    assert timeline.score(np.asarray(predictions))["fp/finger"] == len(expected)
    with pytest.raises(ValueError):
        timeline.score(np.zeros(1))


def test_sparse_unknowns_do_not_become_references_and_human_rejections_veto_hits():
    timeline = R.Timeline()
    t = 1100 + np.arange(150)*4.
    t[90:] += 500 + np.arange(60)*8
    labels = np.full(len(t), -1)
    labels[8:12] = labels[45:50] = labels[125:129] = 1
    labels[15:20] = 0
    answers = [dict(label=0,lo=15,hi=19), dict(label=1,row=11)]
    idx = timeline.add(t, labels, dict(kind="TAP", subtype="double"), answers)
    timeline.seal()
    assert timeline.records[0].refs.tolist() == [t[11], t[47], t[126]]
    p = np.zeros(len(t))
    p[15:19] = p[45:49] = 1
    counts = timeline.score(p[idx])
    assert counts["human_no"] == 1
    assert counts["ref/double"] == 3 and counts["available/double"] == 2
    assert counts["hit/double"] == 1 and counts["pairs"] == 1 and counts["both"] == 0
    p[15:19] = 0
    p[8:12] = 1
    assert timeline.score(p[idx])["both"] == 1
    with pytest.raises(ValueError, match="Locked"):
        timeline.add(t, labels, dict(kind="FINGER", subtype="fist"), [])


def trial(number, f1=.92, hits=95, fp=8, stress=None, doubles=90, rejected=0):
    folds = {}
    for fold in (1,2,3):
        folds[fold] = {}
        for mode in R.MODES:
            bad = stress if mode=="placement" and stress is not None else fp
            folds[fold][mode] = Counter({"fp/finger":bad, "min/finger":1.,
                "available/soft":100, "hit/soft":hits, "ref/soft":120,
                "pairs":100, "both":doubles, "human_no":rejected})
    event = R.combine(folds)
    return SimpleNamespace(number=number, values=[f1, .5, event["event_score"], event["risk"]],
                           user_attrs={"event_cv":event, "mean_size_bytes":1000})


def test_joint_ranking_prefers_fewer_clicks_without_buying_silence():
    search = R.EventSearch([], {}, {})
    ref = trial(1, .935)
    safer = trial(7, .926, hits=94, fp=5)
    trials = {"XGBoost":[ref,trial(2,.934,fp=0,hits=0),trial(3,.931,fp=1,doubles=84)],
              "LightGBM":[safer,trial(8,.928,fp=0,stress=10),trial(9,.90,fp=1),trial(10,.93,fp=4,rejected=1)]}
    ranked = search.shortlist(trials,10)
    assert ranked[:2] == [("LightGBM",safer),("XGBoost",ref)]
    assert search.policy["eligible"] == 2
    assert search.policy["reference"]["trial"] == 1
    assert search.policy["folds"] == [1,2,3]
    assert "placement/false_clicks" in search.plan["LightGBM",8]["guard_failures"]
    assert "nominal/double_both" in search.plan["XGBoost",3]["guard_failures"]
    assert "row_f1" in search.plan["LightGBM",9]["guard_failures"]
    with pytest.raises(RuntimeError, match="No trial"):
        search.shortlist({"XGBoost":[trial(2,hits=0)]},10)


def test_replay_rejects_non_development_folds_before_opening_sources(tmp_path):
    for forbidden in (0,4):
        item = dict(fold=forbidden,sha="blocked")
        with pytest.raises(ValueError, match="development"):
            R.prepare([(item,item)],tmp_path,["x"],tmp_path,lambda *a, **kw:None)
        with pytest.raises(ValueError):
            R.EventSearch(["x"],{},{}).bind(["x"],[1,2,forbidden])
        with pytest.raises(ValueError):
            R.combine({1:{},2:{},forbidden:{}})


@pytest.mark.parametrize("kib", [8,14,96])
def test_starting_trials_are_paired_and_count_towards_the_requested_budget(monkeypatch,kib):
    import train_tap_f1 as T
    monkeypatch.setattr(T, "MAX_MODEL_SIZE_BYTES", kib*1024)
    search = R.EventSearch([str(i) for i in range(50)], {}, {})
    for family, prefix in [("XGBoost","xgb"), ("LightGBM","lgb")]:
        params = []
        study = SimpleNamespace(enqueue_trial=params.append)
        search.enqueue(study, family, 1)
        assert len(params) == 1 and params[0]["n_features"] == 50
        params.clear()
        search.enqueue(study, family, 60)
        assert [p.pop(prefix + "_scale_pos_weight") for p in params] == [10.,4.]
        assert params[0] == params[1]
        assert params[0][prefix+"_n_estimators"] <= T.estimator_limit(family)


def test_xgb_export_extreme_probes_preserve_strict_threshold_and_reject_nan():
    from export_plus import _fold_xgb_strict_less
    transform = lambda k,x: x / np.float32(.25)
    with np.errstate(over="raise"):
        threshold = _fold_xgb_strict_less(1., 0, transform, affine_folded=True)
    assert threshold == np.nextafter(np.float32(.25), np.float32(-np.inf))
    with pytest.raises(ValueError, match="Invalid XGBoost transform"):
        _fold_xgb_strict_less(1., 0, lambda k,x: np.nan, affine_folded=True)



def test_clock_reversal_resets_replay_and_never_matches_between_segments():
    timeline = R.Timeline()
    t = np.tile(1100 + np.arange(12)*4, 2)
    y = np.full(len(t), -1)
    y[3:6] = 1
    y[18:22] = 0
    idx = timeline.add(t, y, dict(kind="TAP",subtype="normal"),
                       [dict(label=1,lo=2,hi=6,row=4),dict(label=0,lo=18,hi=21,row=19)])
    timeline.seal()
    p = np.zeros_like(t,dtype=float)
    p[12:16] = 1
    assert timeline.score(p[idx])["hit/normal"] == 0
    p[:] = 0
    p[16:20] = 1
    assert timeline.score(p[idx])["human_no"] == 1
