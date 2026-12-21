import json

import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor

from event_workstation import activity_psd as psd
from event_workstation.activity_export import export_activity
from event_workstation.activity_replay import compile_replay
import export_plus as EX


def _case(path, family="lgbm"):
    # Deliberately put the selected features in a different order from the
    # context. The generated adapter must follow the fitted model's order.
    slots = [0, psd.COUNT - 1, 2, 1, 3]
    selected = [f"p_core->activity_psd[CH1][{i}]" for i in slots]
    mapping = dict(enumerate(["unused", *selected]))
    (path / "feature_schema.json").write_text(json.dumps({"feature_map": mapping}))
    rng = np.random.default_rng(815)
    raw = rng.integers(150, 480, size=(300, 3, 5), dtype=np.uint16)
    # Ramps reflect a physiological rise. Abrupt >11 dB steps are tested
    # separately as contact changes.
    for i, peak in enumerate((10, 4, 18)):
        start = (70, 130, 235)[i]
        power = np.interp(np.arange(45), [0, 10, 34, 44], [1, peak, peak, 1])
        raw[start:start+45, i] = (raw[start:start+45, i] * power[:, None]).astype(np.uint16)
    raw[164] = raw[163]
    frame = pd.DataFrame(raw.reshape(len(raw), -1), columns=psd.RAW)
    x = psd.extract(frame)[:, :, slots]
    rows = x.reshape(-1, len(selected))
    levels = rows[:, 0]
    y = np.interp(levels, np.percentile(levels, [5, 95]), [0., 1.])
    model = (LGBMRegressor(n_estimators=20, num_leaves=8, n_jobs=1, verbosity=-1)
             if family == "lgbm" else XGBRegressor(n_estimators=12, max_depth=3, n_jobs=1))
    model.fit(rows, y)
    pred = model.booster_.predict(rows, num_threads=1) if family == "lgbm" else model.predict(rows)
    indices = list(range(1, len(mapping)))
    artifact = dict(model=model, indices=indices, preprocessing="none")
    info = dict(group_name="lp_activity", selected_indices=indices)
    return (artifact, info, path, selected, x, np.clip(pred.reshape(-1, 3), 0, 1)), raw


@pytest.mark.parametrize("family", ["lgbm", "xgb"])
def test_activity_shared_tree_and_compiled_firmware_api(tmp_path, family):
    args, raw = _case(tmp_path, family)
    export, parity = export_activity(*args, budget=20480)
    assert export["base_task"] == "REGRESSOR" and export["shared_scalar"]
    assert export["output_count"] == 3 and export["task"] == "MULTI_OUTPUT_REGRESSOR"
    assert export["total_static_data_bytes"] == EX.estimate_compact_tree_payload(args[0])["total_static_data_bytes"]
    assert parity["status"] == "passed" and parity["nonfinite_rejected"]
    assert parity["samples"] == len(raw)
    if parity["object_bytes"] is not None:
        assert export["total_static_data_bytes"] <= parity["object_bytes"] < 20480
        assert parity["object_bss_bytes"] > 0
    if parity["cortex_m4f_bytes"] is not None:
        assert parity["cortex_m4f_bss_bytes"] > 0
    header = tmp_path / "LP_ACTIVITY.h"
    assert "p_core->wl" not in header.read_text() and "cload_lite" not in header.read_text()
    # Replay raw PSD through the packed t_core and compare to the offline path.
    # Reusing the C module verifies that reset clears the prior stream.
    build = tmp_path / "replay"
    build.mkdir()
    replay = compile_replay(header, build)
    out = np.empty((len(raw), 3), np.float32)
    # Independent calculation of the streaming calibration. The array API
    # exposes the original regressor and is checked separately during export.
    context = psd.extract(pd.DataFrame(raw.reshape(len(raw), -1), columns=psd.RAW))
    # All ramps here are shorter than the two-second baseline lock.
    rise = np.minimum(context[:, :, 11], context[:, :, 5] + context[:, :, 10] - context[:, :, 0])
    # Evaluate the absolute slow envelope independently using the embedded
    # piecewise dB interpolation, before taking a median over electrodes.
    knots = [0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512,
             768, 1024, 1536, 2048, 3072, 4096, 6144, 8192, 12288, 16384, 24576, 32768, 49152, 65535]
    db = 10 * np.log10(np.expm1(np.asarray(knots) * (np.log(10.) / 10000)) + .001)
    signal = np.average(np.interp(raw[:, :, 1:], knots, db), weights=[1, 2, 2, 1], axis=2)
    slow = signal.copy()
    base = args[-1]
    expected = np.zeros_like(base)
    active = np.zeros(3, bool)
    filtered = np.zeros(3)
    falling = np.zeros(3, int)
    held = np.zeros(3, int)
    pair_support = np.zeros(3)
    decline = np.zeros(3, int)
    for i in range(1, len(raw)):
        if np.array_equal(raw[i], raw[i-1]):
            slow[i] = slow[i-1]
            expected[i] = expected[i-1]
            continue
        slow[i] = .9 * slow[i-1] + .1 * signal[i]
        if i < 45:
            continue
        f = context[i]
        db = f[:, 5] + f[:, 10] - f[:, 0]
        falling = np.where((f[:, 11] < 6) & (f[:, 10] < 6) & (db - f[:, 11] > 3.5),
                           falling + 1, 0)
        rate = np.where(base[i] >= filtered, .5,
                        np.where(falling >= 2, 1., np.where(active & (f[:, 11] > 2), .35, .5)))
        filtered += rate * (base[i] - filtered)
        filtered[(falling >= 2) & (filtered < .15)] = 0.
        active = (filtered >= .15) | (active & (filtered > .06))
        held = np.where(active & (rise[i] > 3), held + 1, 0)
        support = (held >= 12) & (f[:, 11] + 1 > db)
        local = np.minimum(.22, .15 + (rise[i] - 4.5) * .06)
        score = np.maximum(filtered, np.where(support, local, 0))
        shared = .5 * (rise[i] + np.median(rise[i]))
        adjusted = np.clip(shared + .4 * np.clip(np.median(slow[i]) + 14 - shared, -4, 4),
                           rise[i] - 4 + .6 * np.clip(rise[i] - 5, 0, 5), rise[i] + 2)
        mapped = np.interp(adjusted, [2, 4, 7, 11, 15, 24], [.01, .15, .38, .78, .91, 1.])
        blend = active * np.clip((rise[i] - 3) / 2, 0, 1) * np.clip((score - .06) / .09, 0, 1)
        expected[i] = score + blend * np.maximum(0., mapped - score)
        fast = f[:, 4] + f[:, 10] - f[:, 0]
        drop = f[:, 5] - f[:, 4]
        fall = np.median(drop)
        level = fast + .35 * drop
        target = np.clip(.14 * (np.minimum(level, np.median(level)) - 2), 0., .40)
        target = np.minimum(target, 6 * filtered)
        target[(fast.max() < 8) | ((drop > 1) & (fall > .5))] = 0
        pair_support += np.where(target > pair_support, .8, .26) * (target - pair_support)
        decline = np.where((fall > 1.25) & (drop > .75), decline + 1, 0)
        expected[i] = np.maximum(expected[i], pair_support)
        falling_pair = (decline >= 2) & (fall > 2.5) & (drop > 1)
        retained = np.clip((level - 9) * .1, 0, 1)
        expected[i, falling_pair] *= np.maximum(retained[falling_pair], 1 - .65 * (fall - 2.5))
    for _ in range(2):
        replay(len(raw), raw, out)
        np.testing.assert_allclose(out, expected, atol=7.5e-5)
    assert np.ptp(out, axis=1).max() > 0.5
    assert np.all((out >= 0) & (out <= 1))


def test_activity_does_not_publish_invalid_exports(tmp_path):
    args, _ = _case(tmp_path)
    with pytest.raises(ValueError, match="budget"):
        export_activity(*args, budget=80)
    with pytest.raises(ValueError, match="parity"):
        export_activity(*args[:-1], np.zeros_like(args[-1]), budget=20480)
    args[-2][0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        export_activity(*args, budget=20480)
    assert not (tmp_path / "LP_ACTIVITY.h").exists()


@pytest.mark.parametrize("field", ["p_core->wl[CH1]", "p_core->activity_psd[CH2][0]",
                                    f"p_core->activity_psd[CH1][{psd.COUNT}]"])
def test_activity_rejects_nonlocal_or_unknown_psd_features(tmp_path, field):
    args, _ = _case(tmp_path)
    args[3][0] = field
    schema = {"feature_map": dict(enumerate(["unused", *args[3]]))}
    (tmp_path / "feature_schema.json").write_text(json.dumps(schema))
    with pytest.raises(ValueError, match="Invalid per-channel PSD feature"):
        export_activity(*args, budget=20480)
    assert not (tmp_path / "LP_ACTIVITY.h").exists()


def test_protocol_separates_late_and_onset_windows(tmp_path, monkeypatch):
    from event_workstation import activity_replay as replay
    kind = "SOFT_LONG_PRESS"
    (tmp_path / kind).mkdir()
    t = np.arange(0, 6000, 20)
    raw = np.tile(np.arange(len(t))[:, None], (1, 15)) + 100
    df = pd.DataFrame(raw, columns=psd.RAW)
    df["Timestamp"] = t
    # One qualifying long press and one short press. The response below
    # occurs only in the longer press's late window.
    df["PointerState"] = ((t >= 1400) & (t < 3300) | (t >= 4200) & (t < 4900)).astype(int)
    df.to_csv(tmp_path / kind / "test.csv.gz", index=False)
    header = tmp_path / "model.h"
    header.write_text("test")
    monkeypatch.setattr(replay.labels, "participant_fold", lambda person: 0)

    def fake_predict(n, raw, scores):
        assert n == len(t)
        scores.fill(0)
        scores[(t >= 2400) & (t < 2440), 1] = .25

    monkeypatch.setattr(replay, "compile_replay", lambda *_: fake_predict)
    result = replay.evaluate(header, tmp_path)
    assert result["groups"][kind]["windows"] == 2
    assert result["groups"][kind]["responses"] == 0
    assert result["late_groups"][kind]["windows"] == 1
    assert result["late_groups"][kind]["responses"] == 1


def test_stress_replay_obeys_cached_split_and_source_hash(tmp_path, monkeypatch):
    from event_workstation import activity_replay as replay
    import hashlib

    (tmp_path / "CONNECTED").mkdir()
    t = np.arange(0, 4050, 20)
    raw = np.tile(np.arange(len(t))[:, None], (1, 15)) + 100
    df = pd.DataFrame(raw, columns=psd.RAW)
    df["Timestamp"] = t
    rel = "CONNECTED/alex.csv.gz"
    df.to_csv(tmp_path / rel, index=False)
    header = tmp_path / "model.h"
    header.write_text("test")
    digest = hashlib.sha256(replay.activity.source_bytes(tmp_path / rel)).hexdigest()
    record = dict(path=rel, kind="CONNECTED", fold=0, sha=digest)
    monkeypatch.setattr(replay.labels, "participant_fold", lambda person: 1)
    monkeypatch.setattr(replay, "compile_replay", lambda *_: lambda n, raw, out: out.fill(.02))
    report = replay.evaluate(header, tmp_path, records=[record], stress=True)
    assert report["channel_permutation_exact"]
    assert report["gain_stress"]["0.5"]["mean_absolute_change"] == 0
    assert report["groups"]["CONNECTED"]["windows"] == 3
    assert report["skipped_sources"] == 0
    for changed, skipped in [(dict(record, fold=2), 0), (dict(record, sha="changed"), 1)]:
        revised = replay.evaluate(header, tmp_path, records=[changed])
        assert revised["skipped_sources"] == skipped
        assert revised["groups"]["CONNECTED"]["windows"] == 0
    np.testing.assert_array_equal(replay.scale_power(raw, 1.), raw)


def test_packaged_psd_model_matches_its_validation_and_orders_known_power_levels(tmp_path):
    import hashlib
    from pathlib import Path
    from event_workstation import lp_activity as activity

    root = Path(activity.__file__).parent / "reference"
    report = json.loads((root / "validation.json").read_text())
    header = root / "LP_ACTIVITY.h"
    digest = hashlib.sha256(header.read_bytes()).hexdigest()
    assert digest == report["header_sha256"] == report["replay"]["header_sha256"]
    assert report["c_parity"]["cortex_m4f_bytes"] <= activity.MAX_BYTES
    assert report["export"]["runtime_version"] == 7
    assert "#define LP_ACTIVITY_RUNTIME_VERSION 7" in header.read_text()
    assert report["replay"]["late_groups"]["SOFT_LONG_PRESS"]["sustained_windows"] > 0
    assert report["teacher_version"] == activity.teacher.VERSION
    assert Path(psd.__file__).with_suffix(".h").read_text() in header.read_text()
    assert Path(psd.__file__).with_name("activity_runtime.h").read_text() in header.read_text()
    assert "p_core->wl" not in header.read_text() and "cload_lite" not in header.read_text()
    run = compile_replay(header, tmp_path)
    rng = np.random.default_rng(123)
    raw = rng.integers(180, 220, size=(240, 3, 5), dtype=np.uint16)
    for c, limit in [(1, 7), (2, 45)]:
        ramp = np.interp(np.arange(50), [0, 10, 39, 49], [0, 1, 1, 0])
        raw[100:150, c, 1:] = (raw[100:150, c, 1:] * limit**ramp[:, None]).astype(np.uint16)
    scores = np.empty((len(raw), 3), np.float32)
    run(len(raw), raw, scores)
    quiet, soft, strong = np.median(scores[110:145], axis=0)
    assert quiet < .08 < .15 < soft < strong < 1.001
    assert np.median(scores[180:]) < .08
