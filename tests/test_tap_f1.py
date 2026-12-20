"""The TAP F1 chain: file-level gesture-aware roadmap, inputs, dataset builder, the trainer's one line, event check."""
from __future__ import annotations

import gzip
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "claude_labeling")]

import fold_split as FS  # noqa: E402
import tap_f1_features as F  # noqa: E402
import evaluate_tap_f1 as EV  # noqa: E402


# ------------------------------------------------------------------------------------------------ roadmap
def _csv(path: Path, rows: int, cls: int, seed: int, gz: bool = True):
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"class_id": cls, "Timestamp": np.arange(rows) * 10, "PointerState": 0,
                       "p_core->wl[CH1]": rng.integers(0, 100, rows)})
    text = df.to_csv(index=False).encode()
    if gz:
        path = path.with_name(path.name + ".gz")
        path.write_bytes(gzip.compress(text, mtime=0))
    else:
        path.write_bytes(text)
    return path


def _base(tmp: Path, files):
    doc = dict(schema_version=2, n_folds=5, default_fold_plan="person_disjoint_gesture_aware",
               identity_review_required={"alex": {}}, files=files, summary={}, warnings=[])
    p = tmp / "DATA" / "fold_roadmap.json"
    p.write_text(json.dumps(doc))
    return p


def _rec(fid, cat, gesture, rows, cls=1, bpm=60, sha=None, exclude=False, dup=None):
    name = f"p{fid}_{gesture}_Horizontal_Default_{bpm}bpm_2026-01-01_00-00-{int(fid):02d}.csv"
    return dict(file_id=f"file_{fid}", filename=name, gesture=gesture, bpm=bpm, sample_rows=rows,
                destinations=[dict(dataset="DATA_TAP", category=cat, class_id=cls,
                                   relative_csv_path=f"DATA_TAP/{cat}/{name}")],
                organized_content_sha256=sha or f"sha{fid}", content_sha256=sha or f"sha{fid}", recording_id=f"rec{fid}",
                fold_id=0, canonical_file_id=dup or f"file_{fid}", exclude_from_training=exclude, duplicate_of_file_id=dup)


def test_file_roadmap_is_stratified_stable_and_keeps_duplicates_together(tmp_path):
    files = [_rec(i, "TAP", "midtap", 100 + i) for i in range(10)]
    files += [_rec(20 + i, "FINGER", "fist", 50 + i, cls=3) for i in range(5)]
    files += [_rec(40, "TAP", "midtap", 100, sha="sha3", exclude=True, dup="file_3")]
    for f in files:
        d = f["destinations"][0]
        _csv(tmp_path / "DATA" / d["relative_csv_path"], f["sample_rows"], d["class_id"], int(f["file_id"][5:]))
    _csv(tmp_path / "DATA" / "DATA_TAP" / "FINGER" / "q_new_LeftHand_Pinky_Vertical_Default_60bpm_2026-11-24_15-08-08-246.csv",
         70, 3, 99)                                       # on disk, not in the base roadmap
    base = _base(tmp_path, files)
    out = tmp_path / "DATA" / "fold_roadmap_files.json"
    doc = FS.build_file_roadmap(base, tmp_path / "DATA", out, 5, log=lambda *a: None)
    by = {f["file_id"]: f for f in doc["files"]}
    assert doc["default_fold_plan"] == FS.FILE_PLAN and doc["identity_review_required"] == {}
    taps = [by[f"file_{i}"]["fold_id"] for i in range(10)]
    assert sorted(np.bincount(taps, minlength=5)) == [2, 2, 2, 2, 2]          # each gesture spread over all folds
    assert sorted(by[f"file_{20 + i}"]["fold_id"] for i in range(5)) == [0, 1, 2, 3, 4]
    assert by["file_40"]["fold_id"] == by["file_3"]["fold_id"]                  # a duplicate follows its recording
    new = [f for f in doc["files"] if f.get("added_by")]
    assert len(new) == 1 and new[0]["gesture"] == "pinky" and new[0]["destinations"][0]["class_id"] == 3
    # a rebuild keeps every fold; a new recording is dealt without moving the others
    _csv(tmp_path / "DATA" / "DATA_TAP" / "TAP" / "z_MidTap_Horizontal_Default_60bpm_2026-11-25_10-00-00.csv", 90, 1, 7)
    doc2 = FS.build_file_roadmap(base, tmp_path / "DATA", out, 5, log=lambda *a: None)
    by2 = {f["file_id"]: f for f in doc2["files"]}
    assert all(by2[k]["fold_id"] == v["fold_id"] for k, v in by.items())
    assert len(doc2["files"]) == len(doc["files"]) + 1


def test_roadmap_client_api(tmp_path):
    files = [_rec(i, "TAP", "midtap", 100) for i in range(5)] + [_rec(9, "TAP", "midtap", 100, sha="sha1", exclude=True, dup="file_1")]
    for f in files:
        _csv(tmp_path / "DATA" / f["destinations"][0]["relative_csv_path"], 100, 1, 1)
    base = _base(tmp_path, files)
    out = tmp_path / "DATA" / "fold_roadmap_files.json"
    FS.build_file_roadmap(base, tmp_path / "DATA", out, 5, log=lambda *a: None)
    c = FS.load_roadmap(out, tmp_path / "DATA", require_verified_identities=True)
    recs = c.get_records("DATA_TAP")
    assert len(recs) == 5 and all(r.path.name.endswith(".csv.gz") and r.path.is_file() for r in recs)
    name = files[2]["filename"]
    info = c.get_file_info(tmp_path / "elsewhere" / "TAP" / name, "DATA_TAP")          # a derived folder, plain .csv
    assert info.file_id == "file_2" and not info.exclude_from_training
    assert c.get_file_info(Path(name + ".gz"), "DATA_TAP").file_id == "file_2"
    assert c.get_file_info(Path(files[5]["filename"]), "DATA_TAP").exclude_from_training
    with pytest.raises(FS.RoadmapError):
        c.get_file_info(Path("unknown_file.csv"), "DATA_TAP")
    sp = c.get_split(0, "DATA_TAP")
    assert len(sp["test"]) == 1 and len(sp["train"]) == 4
    # the same recording content in train and test must stop the run
    doc = json.loads(out.read_text())
    leak = dict(doc["files"][0]); leak["file_id"] = "file_leak"; leak["exclude_from_training"] = False
    leak["fold_id"] = (doc["files"][0]["fold_id"] + 1) % 5
    leak["destinations"] = [dict(leak["destinations"][0], relative_csv_path="DATA_TAP/TAP/leak.csv")]
    doc["files"].append(leak); out.write_text(json.dumps(doc))
    with pytest.raises(FS.RoadmapError):
        FS.load_roadmap(out, tmp_path / "DATA").get_split(0, "DATA_TAP")


def test_repo_roadmap_is_file_level():
    p = ROOT / "DATA" / "fold_roadmap_files.json"
    if not p.exists():
        pytest.skip("no DATA/fold_roadmap_files.json in this checkout")
    c = FS.load_roadmap(p, ROOT / "DATA")
    assert c.plan == FS.FILE_PLAN and c.n_folds == 5
    recs = c.get_records("DATA_TAP")
    folds = np.bincount([r.fold_id for r in recs], minlength=5)
    assert folds.min() >= 0.95 * folds.max()
    for k in range(5):
        c.get_split(k, "DATA_TAP")


# ------------------------------------------------------------------------------------------------ inputs
def _raw_columns():
    d = ROOT / "DATA" / "DATA_TAP" / "TAP"
    if not d.exists():
        pytest.skip("no DATA_TAP in this checkout")
    return [c for c in pd.read_csv(sorted(d.glob("*.csv.gz"))[0], nrows=0).columns if c.startswith("p_core->")]


def test_feature_pools_and_firmware_helpers():
    raw = _raw_columns()
    leg, newacc, new, lite = (F.pool(n, raw, wl=True) for n in ("leg", "newacc", "new", "lite"))
    assert set(F.legacy_model_inputs()) <= set(leg) and len(leg) == 190
    assert set(leg) < set(newacc) < set(new) < set(lite)
    assert len(newacc) - len(leg) == 31          # 36 ACC ratios, 5 of them already inputs of the legacy model
    assert not F.needs_lite(new) and F.needs_lite(lite)
    # WL off (the default): no WL field or WL ratio anywhere, the legacy model's inputs all still there
    off = {n: F.pool(n, raw) for n in ("leg", "newacc", "new", "lite")}
    assert [len(off[n]) for n in ("leg", "newacc", "new")] == [181, 212, 346]
    assert not any(F.is_wl(x) for xs in off.values() for x in xs)
    assert set(F.legacy_model_inputs()) <= set(off["leg"])
    assert sum(F.is_wl(x) for x in new) == 18                                      # 9 fields + 9 ratios
    assert sum(x in F.LITE_COLUMNS for x in off["lite"]) == 15                     # Lean-lite is relative: allowed
    with pytest.raises(ValueError):
        F.pool("rfe", raw)                                                         # needs the selected list
    assert F.pool("rfe", raw, selected=["p_core->acc_rate[X][0]"]) == ["p_core->acc_rate[X][0]"]
    fm = F.FeatureMaker(["p_core->a", "p_core->b"], ["p_core->diff(p_core->a, p_core->b)",
                                                     "p_core->ratio(p_core->a, p_core->b)", "p_core->b"])
    X = fm(np.array([[30000, -30000], [5, 1], [65535, 0], [0, 65535], [-3, -5]], np.float32))
    assert X[1, 0] == 4 and X[2, 0] == 32767 and X[3, 0] == -32768                 # int16 saturation
    assert X[0, 0] == 30000 - (65536 - 30000) and X[4, 0] == 2   # diff(uint16, uint16): a negative is value + 65536
    assert X[1, 1] == pytest.approx(3.0) and X[0, 2] == -30000                     # (a + 1) / (b + 1)
    assert fm.float_columns == [1]
    with pytest.raises(KeyError):
        F.FeatureMaker(["p_core->a"], ["p_core->ratio(p_core->a, p_core->zz)"])


def test_candidates_are_pairs_inside_one_modality_without_wl():
    raw = _raw_columns()
    c = F.candidates(raw, emg="all")
    assert len(c) == len(set(c)) == 5127
    assert not any(F.is_wl(x) for x in c) and sum(x in F.LITE_COLUMNS for x in c) == 15
    assert set(F.legacy_model_inputs()) <= set(c)                                 # the old pool is inside, same names
    calls = [x for x in c if x.startswith(("p_core->diff(", "p_core->ratio("))]
    assert len(calls) == 2 * 1431 + 2 * 990 + 153
    for x in calls:                                                                # never ACC with EMG
        assert not ("acc_" in x and "emg_" in x)
        if x.startswith("p_core->ratio("):                                         # ratios only over PSD codes >= 0
            assert "acc_rate" not in x
    fm = F.FeatureMaker(raw + F.LITE_COLUMNS, c)                                    # every candidate computes
    assert len(fm.names) == 5127
    assert len(F.candidates(raw, lite=False, emg="all")) == 5112


def test_wl_wl_head_and_wl_tail_are_all_removed_by_default():
    raw = _raw_columns()
    wl = [c for c in raw if re.search(r"->wl(_head|_tail)?\[", c)]
    assert len(wl) == 9 and all(F.is_wl(c) for c in wl)                  # wl, wl_head, wl_tail x 3 channels
    assert F.DEFAULT_WL is False
    for emg in F.EMG_MODES:                                                # no field, no ratio, no diff on any of them
        assert not any("wl" in x.lower() for x in F.candidates(raw, emg=emg))
    for name in F.POOLS:
        sel = F.candidates(raw)[:50] if name == "rfe" else None
        assert not any("wl" in x.lower() for x in F.pool(name, raw, selected=sel))
    for c in wl:                                                           # a WL input in the selection is refused
        with pytest.raises(ValueError):
            F.pool("rfe", raw, selected=[c])
    assert any("wl" in x.lower() for x in F.candidates(raw, wl=True))      # WL=1 brings them back
    import export_tap_bundle as EX
    assert all(EX.WL_FIELD.search(c) for c in wl) and not EX.WL_FIELD.search("p_core->cload_lite.rise10[CH1]")


def test_default_emg_candidates_are_diffs_inside_one_channel():
    raw = _raw_columns()
    assert F.DEFAULT_EMG == "within"
    c = F.candidates(raw)
    assert len(c) == len(set(c)) == 3237
    emg = [x for x in c if "emg_psd" in x]
    assert len(emg) == 135 and all(x.startswith("p_core->diff(") for x in emg)    # no ratio, no absolute code
    over_time = 0
    for x in emg:
        a, b = re.match(r"^p_core->diff\((p_core->.+?), (p_core->.+)\)$", x).groups()
        assert F.emg_within(a, b)
        over_time += F.emg_over_time(a, b)
    assert over_time == 45                                                           # + 90 zone vs zone
    assert F.emg_within("p_core->emg_psd[0][CH2][3]", "p_core->emg_psd[0][CH2][4]")              # shape
    assert not F.emg_within("p_core->emg_psd[0][CH2][3]", "p_core->emg_psd_mean[CH2][4]")        # slot and zone
    assert not F.emg_within("p_core->emg_psd[0][CH2][3]", "p_core->emg_psd[0][CH1][3]")          # channel vs channel
    assert [x for x in c if "emg_psd" not in x] == [x for x in F.candidates(raw, emg="all") if "emg_psd" not in x]
    assert len(F.FeatureMaker(raw + F.LITE_COLUMNS, c).names) == 3237


def test_augmentation_is_exact_on_codes_and_seeded_by_name():
    import tap_f1_augment as AUG
    raw = _raw_columns()
    rng = np.random.default_rng(0)
    B = rng.integers(0, 20000, (50, len(raw))).astype(np.float32)
    emg, wl = AUG.indices(raw)
    assert AUG.draw("a.csv")["gain"].tolist() == AUG.draw("a.csv")["gain"].tolist()       # same file, same draw
    assert AUG.draw("a.csv")["gain"].tolist() != AUG.draw("b.csv")["gain"].tolist()
    ident = dict(gain=np.ones(3), tilt=np.ones((3, 5)), add=np.zeros((3, 5)), mix=0.0)
    assert np.array_equal(AUG.apply(B, raw, ident), B)                                       # nothing changes
    g = dict(ident, gain=np.array([2.0, 1.0, 1.0]))                                          # +6 dB on CH1
    Y = AUG.apply(B, raw, g)
    p = np.power(10.0, B[:, emg[:, 0].reshape(-1)] / 1e4) - 1
    want = np.clip(np.round(1e4 * np.log10(1 + 4 * p)), 0, 65535)
    assert np.array_equal(Y[:, emg[:, 0].reshape(-1)], want)                                 # power x 4, re-encoded
    assert np.array_equal(Y[:, emg[:, 1:].reshape(-1)], B[:, emg[:, 1:].reshape(-1)])        # other channels kept
    acc = [i for i, c in enumerate(raw) if c.startswith("p_core->acc_")]
    for k in AUG.STRESS_KINDS + ("train",):
        d = AUG.draw("x.csv") if k == "train" else AUG.stress("x.csv", k)
        Y = AUG.apply(B, raw, d)
        assert np.array_equal(Y[:, acc], B[:, acc])                                          # ACC untouched
        assert np.isfinite(Y).all() and (Y[:, emg.reshape(-1)] >= 0).all()
    h = AUG.stress("x.csv", "hum2")["add"]
    assert (h[:, 2] > 0).all() and not h[:, [0, 1, 3, 4]].any()                              # one zone only


def test_robust_emg_candidates_are_change_over_time_inside_one_channel_and_zone():
    raw = _raw_columns()
    c = F.candidates(raw, emg="robust")
    assert len(c) == len(set(c)) == 3192
    emg = [x for x in c if "emg_psd" in x]
    assert len(emg) == 90 and all(x.startswith(("p_core->diff(", "p_core->ratio(")) for x in emg)   # no absolute code
    for x in emg:
        a, b = re.match(r"^p_core->(?:diff|ratio)\((p_core->.+?), (p_core->.+)\)$", x).groups()
        assert F.emg_over_time(a, b)                                               # same channel and zone, other slot
    assert F.emg_over_time("p_core->emg_psd[0][CH2][3]", "p_core->emg_psd_mean[CH2][3]")
    assert not F.emg_over_time("p_core->emg_psd[0][CH2][3]", "p_core->emg_psd_mean[CH1][3]")   # channel vs channel
    assert not F.emg_over_time("p_core->emg_psd[0][CH2][3]", "p_core->emg_psd[0][CH2][4]")     # zone vs zone
    assert [x for x in c if "emg_psd" not in x] == [x for x in F.candidates(raw) if "emg_psd" not in x]   # rest as before
    assert len(F.FeatureMaker(raw + F.LITE_COLUMNS, c).names) == 3192


def test_rfe_keeps_the_informative_input_and_drops_twins(tmp_path):
    pytest.importorskip("lightgbm")
    import select_tap_f1_features as SEL
    rng = np.random.default_rng(1)
    n, cols = 6000, [f"p_core->acc_psd[0][X][{i}]" for i in range(50)]
    B = rng.normal(100, 20, (n, len(cols))).astype(np.float32)
    B[:, 1] = B[:, 0]                                                              # an exact twin of field 0
    y = ((B[:, 2] - B[:, 3]) > 25).astype(np.int8)                                 # the tap depends on 2 - 3 only
    fold = np.repeat(np.arange(1, 5), n // 4).astype(np.int8)
    np.save(tmp_path / "base.npy", B); np.save(tmp_path / "y.npy", y); np.save(tmp_path / "fold.npy", fold)
    (tmp_path / "meta.json").write_text(json.dumps(dict(base_cols=cols)))
    key = "p_core->diff(p_core->acc_psd[0][X][2], p_core->acc_psd[0][X][3])"
    cands = cols + [key] + [f"p_core->ratio({cols[i]}, {cols[i + 1]})" for i in range(10, 30)]
    selected, report = SEL.select(tmp_path, cands, workers=1, threads=1, log=lambda *a: None)
    assert key in selected
    assert not (cols[0] in selected and cols[1] in selected)                       # twins: one of them at most
    assert SEL.MIN_KEEP <= len(selected) <= SEL.MAX_KEEP and report["rounds"][0]["n"] >= len(selected)
    assert selected == sorted(selected, key=cands.index)                           # candidate order
    assert "kept" in SEL.report_markdown(report)


# ------------------------------------------------------------------------------------------------ builder + trainer
def _real_tap_file():
    d = ROOT / "DATA" / "DATA_TAP" / "TAP"
    fs = sorted(d.glob("*MidTap*.csv.gz")) if d.exists() else []
    return fs[0] if fs else None


def test_builder_writes_labels_inputs_and_passthrough(tmp_path):
    import build_tap_f1_dataset as B
    src = _real_tap_file()
    if src is None:
        pytest.skip("no DATA_TAP in this checkout")
    rel = src.relative_to(ROOT / "DATA").as_posix().removesuffix(".gz")
    out = tmp_path / "TAP" / Path(rel).name
    r = B.one((rel, str(out), "legacy", "newacc", 1.0, False))
    assert r["status"] == "written", r
    df = pd.read_csv(out)
    raw = pd.read_csv(src)
    assert len(df) == len(raw) and set(df.state.unique()) <= {0, 1} and (df.state == 1).sum() == r["tap_rows"] > 0
    assert (df.class_id == raw.class_id).all() and (df.timestamp == raw.Timestamp).all()
    assert set(df.weight.unique()) == {0.5, 1.0} and (df.weight[df.state == 1] == 1).all()   # edge0.5 by default
    g_out = tmp_path / "golden" / Path(rel).name
    g = B.one((rel, str(g_out), "golden", "newacc", 1.0, False))  # golden: no tap of legacy lost, the rows next to
    dg = pd.read_csv(g_out)                                        # every tap left out (-1)
    assert g["status"] == "written" and set(dg.state.unique()) == {-1, 0, 1}
    assert ((df.state == 1) <= (dg.state == 1)).all() and (dg.state == 1).sum() == g["tap_rows"] >= r["tap_rows"]
    names = F.pool("newacc", raw.columns)
    assert [c for c in df.columns if c.startswith("p_core->")] == names and not any(F.is_wl(c) for c in names)
    a, b = "p_core->acc_psd[0][Z][2]", "p_core->acc_psd_mean[Z][2]"
    np.testing.assert_allclose(df[f"p_core->ratio({a}, {b})"], (raw[a] + 1) / (raw[b] + 1), rtol=1e-6)


def test_trainer_one_line_drops_unknown_rows(tmp_path):
    pytest.importorskip("optuna"); pytest.importorskip("xgboost"); pytest.importorskip("pyarrow")
    import train_tap_f1 as T
    names = ["p_core->a", "p_core->b"]
    df = pd.DataFrame({"p_core->a": np.arange(10.0), "p_core->b": 1.0, "state": [0, 1, -1, -1, 1, 0, 0, -1, 1, 0],
                       "class_id": 1})
    p = tmp_path / "x.csv"; df.to_csv(p, index=False)
    res = T._process_file_worker((0, p, 2, 1), names, tmp_path, tmp_path, 1)
    assert res.success, res.error
    out = pd.read_parquet(tmp_path / "000000.parquet")
    assert len(out) == 7 and sorted(out.state.unique()) == [0, 1] and int(out.state.sum()) == 3
    assert list(out["p_core->a"]) == [0, 1, 4, 5, 6, 8, 9]                       # the -1 rows are gone, nothing else
    assert (out.roadmap_fold_id == 2).all() and (out.weight == 1).all()           # no weight column: 1
    df["weight"] = np.arange(10) + 1.0
    df.to_csv(p, index=False)
    assert T._process_file_worker((1, p, 2, 1), names, tmp_path, tmp_path, 1).success
    assert list(pd.read_parquet(tmp_path / "000001.parquet").weight) == [1, 2, 5, 6, 7, 9, 10]   # follow their rows
    df["weight"] = 0.0
    df.to_csv(p, index=False)
    assert not T._process_file_worker((2, p, 2, 1), names, tmp_path, tmp_path, 1).success     # 0 is refused
    assert T.active_weights(np.ones(5)) is None and T.active_weights(None) is None           # the legacy fit exactly
    assert list(T.active_weights(np.array([1, 3, 0.5]))) == [1, 3, 0.5]
    import gesture_constants as G
    assert T.MAX_MODEL_SIZE_BYTES == G.MAX_MODEL_SIZE_BYTES == 102400
    assert T.MIN_REALISTIC_SIZE == G.MIN_REALISTIC_SIZE == 6144 and T.DEFAULT_THRESHOLD == 0.85
    assert T.FOLD_ROADMAP_PATH.name == "fold_roadmap_files.json" and T.DATA_FOLDER == "DATA/DATA_TAP_F1/"
    import build_tap_f1_dataset as B
    assert B.TEST_FOLD == T.TEST_FOLD_ID                         # the feature elimination never sees the test fold


# ------------------------------------------------------------------------------------------------ event check
def test_events_refractory_presses_and_counts():
    t = np.arange(0, 2000, 10.0)
    s = np.zeros_like(t)
    s[(t >= 500) & (t < 530)] = 0.9; s[(t >= 600) & (t < 620)] = 0.95        # 2nd rise 100 ms later: refractory
    s[(t >= 1200) & (t < 1220)] = 0.9
    assert list(EV.events(t, s, 0.85)) == [500.0, 1200.0]
    ptr = np.zeros(len(t), bool); ptr[(t >= 480) & (t < 560)] = True
    ptr[(t >= 580) & (t < 600)] = True                                         # 30 ms after release: a bounce
    ptr[(t >= 1500) & (t < 1580)] = True                                       # no event: a missed tap
    assert list(EV.presses(t, ptr)) == [480.0, 1500.0]
    c = EV.Counts(ths=[0.85])
    c.add("TAP", "a_MidTap_x.csv", t, ptr, s)
    c.add("FINGER", "a_Fist&Stretch_x.csv", t, ptr, s)
    c.add("FINGER", "a_Pinky_x.csv", t, ptr, np.zeros_like(s))
    m = c.at(0.85)
    assert m["normal"] == 0.5 and m["taps"] == 0.5
    assert m["fpm_fist"] == pytest.approx(2 / (1990 / 6e4)) and m["fpm_finger"] == 0.0


def test_thin_tap_rows_only_thins_tap_recordings():
    import build_tap_f1_dataset as B
    y = np.array([0, 1, 1, 0, -1, 0, 1, 0], np.int8)
    t = B.thin_tap_rows(y, "TAP", 0.5)
    assert list(t) == [0, -1, 1, -1, -1, -1, 1, -1]                # every 2nd row trains; -1 stays -1
    assert list(B.thin_tap_rows(y, "FINGER", 0.5)) == list(y)       # movement recordings keep every row
    assert list(B.thin_tap_rows(y, "SWIPE", 1.0)) == list(y)


# ------------------------------------------------------------------------------------------------ back test, bundle
def test_backtest_replay_counts_taps_doubles_and_false_events(monkeypatch):
    import backtest_tap_f1 as BT
    t = np.arange(0, 7000, 10.0)
    q = np.zeros(len(t), np.int16)
    ptr = np.zeros(len(t), bool)
    for on in (1500, 3500):                                  # two single taps, the 2nd one missed by the model
        ptr[(t >= on) & (t < on + 80)] = True
    q[(t >= 1520) & (t < 1560)] = 19                         # tap 1: onset 20 ms after the press
    q[(t >= 300) & (t < 340)] = 19                           # in the 1.1 s warm-up: the firmware does not run
    r = BT.replay("TAP", "x_MidTap_Vertical_Default_60bpm_x.csv", t, ptr, q, fires=(18,))
    s = BT.summarize(r[18])
    assert s["taps"] == 0.5 and s["presses"] == 2 and s["single_as_double"] == 0.0
    pair = np.zeros(len(t), bool); qd = np.zeros(len(t), np.int16)
    pair[(t >= 2000) & (t < 2060)] = True; pair[(t >= 2250) & (t < 2310)] = True      # a double tap, 250 ms apart
    qd[(t >= 2010) & (t < 2050)] = 19; qd[(t >= 2260) & (t < 2300)] = 16             # 2nd tap: 0.80 >= SECOND 0.75
    d = BT.summarize(BT.replay("TAP", "x_DoubleTaps_Vertical_Default_40bpm_x.csv", t, pair, qd, fires=(18,))[18])
    assert d["double_pairs"] == 1.0 and d["taps"] == 1.0
    qd[(t >= 2050) & (t < 2260)] = 12                         # the score never falls below 0.50: one tap, one click
    d = BT.summarize(BT.replay("TAP", "x_DoubleTaps_Vertical_Default_40bpm_x.csv", t, pair, qd, fires=(18,))[18])
    assert d["double_pairs"] == 0.0 and d["taps"] == 0.5
    sb = np.zeros(len(t), np.int16); sb[(t >= 1520) & (t < 1560)] = 19; sb[(t >= 1800) & (t < 1840)] = 15
    s2 = BT.summarize(BT.replay("TAP", "x_MidTap_Vertical_Default_60bpm_x.csv", t, ptr, sb, fires=(18,))[18])
    assert s2["single_as_double"] == 0.5                     # a bump 280 ms after tap 1: an extra click
    qn = np.zeros(len(t), np.int16); qn[(t >= 3000) & (t < 3050)] = 19            # one false tap in a fist recording
    n = BT.summarize(BT.replay("FINGER", "x_Fist&Stretch_Horizontal_x.csv", t, np.zeros(len(t), bool), qn, fires=(18,))[18])
    assert n["false_fist_pm"] == pytest.approx(1 / ((6990 - BT.WARMUP_MS) / 6e4)) and n["false_finger_pm"] == 0.0
    assert n["false_weighted_pm"] == pytest.approx(n["false_fist_pm"])
    assert n["U_se"] > 0                       # one event in 0.1 min: the false rate is far from known
    assert BT.levels([0.0, 0.0249, 0.025, 0.8749, 0.875, 1.0]).tolist() == [0, 0, 1, 17, 18, 20]   # nearest 0.05


def test_backtest_runs_last_as_long_as_on_the_device(monkeypatch):
    """a recording that lost rows over BLE: the rule's device runs (225 a second) are fewer of its rows (the window
    of 4 runs and the 120 runs of the next-tap window)"""
    import backtest_tap_f1 as BT
    monkeypatch.setattr(BT, "WINDOW_RUNS", 4)
    monkeypatch.setattr(BT, "DEVICE_RUNS_PER_S", 225.0)
    at = lambda rate: np.arange(0, 10000, 1000.0 / rate)
    monkeypatch.setattr(BT, "HOLD", "device")
    cfgs = [BT.config(18, BT.rows_per_run(at(r))) for r in (225, 174, 130, 60, 400)]
    assert [c.window for c in cfgs] == [4, 3, 2, 1, 4] and [c.second_runs for c in cfgs] == [120, 93, 69, 32, 120]
    assert (cfgs[0].fire, cfgs[0].second, cfgs[0].rearm) == (18, 15, 10) and BT.config(12).rearm == 8   # rearm < second
    t = at(130); q = np.zeros(len(t), np.int16); q[np.flatnonzero(t >= 3000)[:3]] = 19   # 3 rows: 23 ms of signal
    fist = lambda: BT.summarize(BT.replay("FINGER", "x_Fist&Stretch_Horizontal_x.csv", t, np.zeros(len(t), bool), q,
                                          fires=(18,))[18])["false_fist_pm"]
    assert fist() > 0                                              # longer than 4 device runs: a click on the device
    monkeypatch.setattr(BT, "HOLD", "rows")
    assert BT.rows_per_run(at(130)) == 1.0 and fist() == 0.0       # 4 recorded rows: the mean of 3 x 19 + 0 < 0.90


def test_backtest_counts_clicks_on_tap_like_movement(monkeypatch):
    """tap-like movement (off-beat tap-signature jolts under no press): the share that got a click, added to the false
    rate in U (weight 2 of the movement kinds' 10), without diluting the movement kinds"""
    import backtest_tap_f1 as BT
    t = np.arange(0, 7000, 10.0); q = np.zeros(len(t), np.int16); ptr = np.zeros(len(t), bool)
    for on in (1500, 3500):
        ptr[(t >= on) & (t < on + 80)] = True
        q[(t >= on + 10) & (t < on + 60)] = 19                     # both presses clicked
    q[(t >= 2010) & (t < 2060)] = 19                               # a click on the first tap-like movement only
    like = np.array([500.0, 2000.0, 4500.0])                       # 500: in the warm-up, not counted
    r = BT.replay("TAP", "x_MidTap_Vertical_Default_60bpm_x.csv", t, ptr, q, fires=(18,), like=like)
    monkeypatch.setattr(BT, "TAPLIKE_WEIGHT", 2.0)
    s = BT.summarize(r[18])
    assert s["taplike_n"] == 2 and s["taplike"] == 0.5 and s["taps"] == 1.0
    assert s["false_taplike_pm"] == pytest.approx(0.5 * BT.TAPLIKE_PER_MIN)
    assert s["taplike_term"] == pytest.approx(2.0 / BT.KIND_WEIGHT_SUM * s["false_taplike_pm"])
    assert s["false_weighted_pm"] == 0.0                           # the movement kinds' mean is unchanged
    assert s["U"] == pytest.approx(100.0 - BT.LAMBDA * s["taplike_term"]) and s["U_se"] > 0
    monkeypatch.setattr(BT, "TAPLIKE_WEIGHT", 0.0)                 # reported, not counted
    assert BT.summarize(r[18])["U"] == pytest.approx(100.0)
    assert BT.summarize(BT.replay("TAP", "x.csv", t, ptr, q, fires=(18,))[18])["taplike_n"] == 0


def test_backtest_fire_is_the_highest_within_one_standard_error_of_the_best():
    import backtest_tap_f1 as BT
    curve = {12: dict(U=75.0, U_se=4.0), 13: dict(U=74.0, U_se=4.0), 14: dict(U=71.5, U_se=4.0),
             15: dict(U=70.0, U_se=4.0), 16: dict(U=60.0, U_se=4.0)}
    assert BT.pick_fire(curve, 1.0) == (14, 12)       # 71.5 >= 75 - 4; 70.0 is not
    assert BT.pick_fire(curve, 0.0) == (12, 12)       # the best U as is
    assert BT.FIRE_SE == 0.0 and BT.pick_fire(curve) == (12, 12)    # the default since 2026-12-02 (BACKTEST_FIRE_SE)
    assert BT.pick_fire(curve, 2.0) == (15, 12)


def test_backtest_budget_rule_takes_the_most_taps_under_the_false_tap_limit():
    import backtest_tap_f1 as BT
    c = {f: dict(taps=1.0 - 0.04 * (f - 5), false=6.0 / (f - 4), false_se=0.3, U=60.0 - abs(f - 12)) for f in range(5, 20)}
    # false taps: 6.0, 3.0, 2.0, 1.5, 1.2, 1.0, 0.86, 0.75 ... per minute at FIRE 0.25, 0.30, 0.35 ...
    assert BT.pick_fire_budget(c, 0.0, 1.0) == (10, 2)             # 1.0 <= 1.0: FIRE 0.50, the most taps that fit
    assert BT.pick_fire_budget(c, 1.0, 1.0) == (13, 2)             # + 1 SE: 0.67 + 0.3 <= 1.0 -> FIRE 0.65
    assert BT.pick_fire_budget(c, 1.0, 0.45) == (18, 1)            # with the margin nothing fits; 0.43 alone does
    assert BT.pick_fire_budget(c, 1.0, 0.1) == (12, 0)             # nothing fits: the best U, not a silent model


def test_trainer_objectives_are_skill_scores(monkeypatch):
    import train_tap_f1 as T
    y = np.r_[np.zeros(90), np.ones(10)]
    for o in ("brier", "logloss"):
        monkeypatch.setattr(T, "OBJECTIVE", o)
        assert T.objective_score(y, y) == pytest.approx(1.0)                   # perfect
        assert T.objective_score(y, np.full(100, 0.1)) == pytest.approx(0.0, abs=1e-9)   # the base rate: no skill
        assert T.objective_score(y, 1 - y) < 0
        calibrated = np.where(y > 0, 0.6, 0.05)
        assert T.objective_score(y, calibrated) > T.objective_score(y, np.where(y > 0, 0.99, 0.3))  # no over-firing
    monkeypatch.setattr(T, "OBJECTIVE", "f1")
    assert T.objective_score(y, np.where(y > 0, 0.9, 0.0)) == 1.0 and T.objective_score(y, np.where(y > 0, 0.8, 0)) == 0


FAKE_MODEL = """#ifndef TAP_MODEL_H
#define TAP_MODEL_H
#include <math.h>
#include <stdint.h>
#include "core_type_def.h"
#define TAP_NUM_FEATURES 1u
#define TAP_NUM_TREES 1u
#define TAP_FORCE_INLINE static inline
/* stand-in for an export_plus model: the test writes the Q20 score into cload_lite.xm[CH1] */
TAP_FORCE_INLINE uint8_t tap_probability_q20(const t_core* p_core)
{
    const int16_t q = p_core->cload_lite.xm[CH1];
    return (uint8_t) (q < 0 ? 0 : (q > 20 ? 20 : q));
}
#endif /* TAP_MODEL_H */
"""


@pytest.mark.parametrize("window,second_runs", [(4, 120), (3, 0), (1, 120)])
def test_firmware_files_click_exactly_like_the_back_test(tmp_path, window, second_runs):
    """the exported core_type_def.h + tap_gestures.h + model_execution.c (the firmware's own files with the back
    test's settings), compiled and run, click at the same rows as the back test's Python twin: the warm-up in model
    runs, one click per tap, the mean of the last runs, the re-arm, the next-tap window (on and off); no clock"""
    import ctypes
    import shutil
    sys.path.insert(0, str(ROOT / "research" / "gesture"))
    import backtest_tap_f1 as BT
    import export_tap_bundle as EB
    if not (shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")):
        pytest.skip("no C compiler")
    facts, fields = EB.model_facts(FAKE_MODEL)
    assert facts["prefix"] == "tap" and fields == ["p_core->cload_lite.xm[CH1]"]
    core, lite = EB.core_members(EB.read_template("core_type_def.h")[0])
    assert {"acc_psd", "emg_psd_mean", "acc_rate", "cload_lite", "diff", "ratio", "wl"} <= core
    assert lite == {"rise10", "fall10", "range10", "dev3", "xm"} and not EB.missing_fields(fields, core, lite)
    assert EB.missing_fields(["p_core->cload_lite.min10[CH1]"], core, lite)          # an older Lean-lite model
    choice = dict(tap_rule=BT.TAP_RULE, fire_q20=14, second_q20=11, rearm_q20=8, window_runs=window,
                  second_runs=second_runs, warmup_runs=BT.WARMUP_RUNS, fold=0, recordings=0, se_rule=1.0, fire_se=0.0,
                  nominal={k: 0.0 for k in ("taps", "false_pm", "false_fist_pm", "false_finger_pm", "false_wrist_pm",
                                            "false_arm_pm", "false_band_pm")})
    fw = tmp_path / "fw"; fw.mkdir()
    (fw / "tap_model.h").write_text(FAKE_MODEL)
    shutil.copyfile(EB.TEMPLATES / "core_type_def.h", fw / "core_type_def.h")
    tg, nl = EB.read_template("tap_gestures.h")
    EB.write_like(fw / "tap_gestures.h", EB.tap_gestures_h(tg, choice, facts, "fake", "tap_model.h", "now"), nl)
    me, nl = EB.read_template("model_execution.c")
    EB.write_like(fw / "model_execution.c", EB.model_execution_c(me, choice, facts, "fake", "tap_model.h", fields, "now"), nl)
    text = (fw / "tap_gestures.h").read_text()
    assert "#define TG_FIRE_Q20 (14u)" in text and "#define TG_SECOND_Q20 (11u)" in text
    assert "#define TG_REARM_Q20 (8u)" in text and f"#define TG_WINDOW_RUNS ({window}u)" in text
    assert f"#define TG_SECOND_RUNS ({second_runs}u)" in text and "NOTE" not in text and "now_ms" not in text
    mc = (fw / "model_execution.c").read_text()
    assert "tap_probability_q20(&m_feat_core)" in mc and "GESTURE_NOW_MS" not in mc and "0.70" in mc
    so, strict, warn, _ = EB.builds(fw, "tap_model.h", facts, fields, EB.core_dims([]), tmp_path / "build")
    assert strict, warn                                                   # -Wall -Wextra -Werror, as the firmware
    cfg = EB.tg_config(choice)
    assert (cfg.fire, cfg.second, cfg.rearm, cfg.window, cfg.second_runs) == (14, 11, 8, window, second_runs)
    rng = np.random.default_rng(window + second_runs)
    total = 0
    for k in range(30):
        n = 3000
        q = np.clip(np.round(rng.normal(1.0, 1.5, n)), 0, 20).astype(np.int16)
        for on in rng.choice(n - 40, 25, replace=False):         # taps, close pairs, bumps
            q[on:on + rng.integers(3, 12)] = rng.integers(8, 21)
        x = np.ascontiguousarray(q.astype(np.float32)[:, None])
        buf = np.zeros(2 * n + 8, np.uint32); qc = np.zeros(n, np.uint8); nodes = np.zeros(n, np.uint32)
        m = so.host_replay(x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), n,
                           buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)), len(buf),
                           qc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), nodes.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)))
        assert (qc == q).all()
        want = BT.clicks(q, cfg)
        assert buf[:m].tolist() == want, (k, buf[:m][:5].tolist(), want[:5])
        total += m
        assert not any(v < BT.WARMUP_RUNS for v in want)                 # nothing in the warm-up
    assert total > 150
    old = {**choice, "tap_rule": None}                                     # a choice of the rule before 2026-12-02
    assert "NOTE: this FIRE was chosen for the tap rule used before" in EB.tap_gestures_h(tg, old, facts, "f", "m.h", "now")


# ------------------------------------------------------------------------------------------------ labels zip
def test_labels_zip_appends_one_column_and_changes_nothing_else():
    import export_tap_labels as X
    y = np.array([0, 1, -1], np.int8)
    assert X.with_column("a,b\n1,2\n3,4\n5,6\n", y) == "a,b,tap_label\n1,2,0\n3,4,1\n5,6,-1\n"
    assert X.with_column("a,b\r\n1,2\r\n3,4\r\n5,6\r\n", y) == "a,b,tap_label\r\n1,2,0\r\n3,4,1\r\n5,6,-1\r\n"
    assert X.with_column("a,b\n1,2\n3,4\n5,6", y) == "a,b,tap_label\n1,2,0\n3,4,1\n5,6,-1\n"      # no final newline
    assert X.with_column("a,b\n1,2\n\n3,4\n", y) is None             # a blank row: written through pandas instead
    assert X.with_column("a,tap_label\n1,2\n3,4\n5,6\n", y) is None   # the column is there already
    assert X.with_column("a,b\n1,2\n", y) is None                     # rows and labels disagree


def test_labels_zip_holds_only_tap_and_swipe_recordings_with_make_trains_labels(tmp_path):
    if not (ROOT / "DATA" / "DATA_TAP" / "TAP").exists():
        pytest.skip("no DATA_TAP in this checkout")
    import zipfile
    import build_tap_f1_dataset as B
    import export_tap_labels as X
    out = tmp_path / "labels.zip"
    infos = X.export(out, limit=1, workers=1, log=lambda *a: None)
    assert len(infos) == 2 and not any("error" in x for x in infos)
    with zipfile.ZipFile(out) as zf:
        names = sorted(zf.namelist())
        assert [n.split("/")[0] for n in names] == ["SWIPE", "TAP"] and all(n.endswith(".csv") for n in names)
        for n in names:
            src = B._source(f"DATA_TAP/{n}")
            raw = pd.read_csv(src, low_memory=False)
            got = pd.read_csv(zf.open(n), low_memory=False)
            pd.testing.assert_frame_equal(got.drop(columns=X.COLUMN), raw)
            y, _ = B.labels(raw, n.split("/")[0], src.name, B.DEFAULT_LABELS, src)      # make train's labels
            assert np.array_equal(got[X.COLUMN].to_numpy(), y) and (y == 1).any()


# ------------------------------------------------------------------------------------------------ tap on hand
def test_training_weights_tap_on_hand_and_the_rows_around_a_tap():
    import build_tap_f1_dataset as B
    t = np.arange(0, 2000, 10.0)
    y = np.zeros(len(t), np.int8); y[100:104] = 1; y[150] = -1                    # tap top at 1000..1030 ms
    w = B.row_weights(y, t, "TAP", "a_MidTap_Horizontal.csv")                     # default NEGW=0.5, NEGROWS=edge
    edge = (t >= 800) & (t <= 1330) & (y == 0)
    assert (w[edge] == 0.5).all() and (w[~edge] == 1).all()                      # 200 ms before .. 300 ms after
    assert (B.row_weights(y, t, "SWIPE", "a.csv", 3, 0.5, "all")[y == 0] == 0.5).all()
    assert (B.row_weights(y, t, "TAP", "a.csv", 3, 1.0, "edge") == 1).all()      # 1: as before
    hand = B.row_weights(np.zeros(len(t)), t, "WRIST", "q_new_LeftHand_Tap_on_Hand_Horizontal_60bpm.csv")
    assert (hand == 3).all()
    for name in ("hadas_TaponHand_Vertical.csv", "a_WristCircle.csv"):
        assert (B.row_weights(np.zeros(len(t)), t, "WRIST", name, 2.0) == (2.0 if "Tapon" in name else 1.0)).all()
    zero = np.zeros(len(t))                                                       # fist: the counterweight
    assert (B.row_weights(zero, t, "FINGER", "q_new_LeftHand_Fist_&_Stretch_H.csv") == 3).all()
    assert (B.row_weights(zero, t, "FINGER", "a_Fist_Stretch_H.csv", fist=1.0) == 1).all()
    assert (B.row_weights(zero, t, "FINGER", "s_tap_on_LeftHand_Pinky_H.csv") == 1).all()      # finger: 1
    assert (B.row_weights(zero, t, "FINGER", "s_tap_on_LeftHand_Pinky_H.csv", finger=2.0) == 2).all()
    assert (B.row_weights(zero, t, "BAND", "a_TapOnTheBand.csv") == 1).all()


def test_tap_on_hand_is_a_movement_kind_of_its_own_counted_twice():
    import backtest_tap_f1 as BT
    for name, folder, kind in (("q_new_LeftHand_Tap_on_Hand_H.csv", "WRIST", "hand"), ("hadas_TaponHand_V.csv", "WRIST", "hand"),
                               ("s_tap_on_LeftHand_Tap_on_Hand_R.csv", "WRIST", "hand"), ("a_TapOnTheBand.csv", "BAND", "band"),
                               ("s_tap_on_LeftHand_Pinky_H.csv", "FINGER", "finger"), ("a_WristCircle.csv", "WRIST", "wrist"),
                               ("a_Fist_&_Stretch.csv", "FINGER", "fist")):
        assert EV.rec_kind(folder, f"DATA_TAP/{folder}/{name}") == kind, name
    assert "hand" in EV.NEG_KINDS and BT.KIND_WEIGHT["hand"] == BT.KIND_WEIGHT["fist"] == 2.0
    c = {"min|fist": 1.0, "false|fist": 0, "min|hand": 1.0, "false|hand": 4, "min|wrist": 1.0, "false|wrist": 0}
    m = BT.summarize(c)
    assert m["false_hand_pm"] == 4 and m["false_weighted_pm"] == pytest.approx(2 * 4 / (2 + 2 + 1))
