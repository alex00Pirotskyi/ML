from dataclasses import dataclass
from types import SimpleNamespace
from typing import Optional

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from event_workstation import continuous_tap as CT
from event_workstation import engine as E, simple_web as W, v10_check as VC
from event_workstation.web import LocalHostOnly

ROWS = 900
DT = 6.0
SHA = "a" * 64

GATES = dict(MINIMUM_DOMINANT_AXIS_REST_RATIO=1.5, MINIMUM_DOMINANT_AXIS_REST_SCORE=6.,
             MINIMUM_TOTAL_POWER_REST_RATIO=1.2, MINIMUM_TOTAL_POWER_REST_SCORE=5.,
             MINIMUM_DOMINANCE_OVER_SECOND_AXIS=1.15, MINIMUM_DOMINANT_SCORE_SHARE=.38,
             MINIMUM_LOCAL_PROMINENCE_SIGMA=3., EXPECTED_PEAK_OFFSET_FROM_PRESS=6)


@dataclass
class Report:
    accepted: bool
    reason: str
    press_index: int
    release_index: int
    search_start: int
    search_end: int
    peak_index: Optional[int] = None
    label_start: Optional[int] = None
    label_end: Optional[int] = None
    dominant_rest_ratio: Optional[float] = None
    dominant_rest_score: Optional[float] = None
    total_rest_ratio: Optional[float] = None
    total_rest_score: Optional[float] = None
    dominance_over_second_axis: Optional[float] = None
    dominant_score_share: Optional[float] = None
    local_prominence_sigma: Optional[float] = None


def accepted(peak, scale):
    """An accepted V10 report whose every gate is passed by `scale` (dominance by `scale` too)."""
    g = GATES
    return Report(True, "accepted", peak - 6, peak + 20, peak - 10, peak + 10, peak, peak - 6, peak + 6,
                  g["MINIMUM_DOMINANT_AXIS_REST_RATIO"] * 2, g["MINIMUM_DOMINANT_AXIS_REST_SCORE"] * 2,
                  g["MINIMUM_TOTAL_POWER_REST_RATIO"] * 2, g["MINIMUM_TOTAL_POWER_REST_SCORE"] * 2,
                  g["MINIMUM_DOMINANCE_OVER_SECOND_AXIS"] * scale, g["MINIMUM_DOMINANT_SCORE_SHARE"] * 2,
                  g["MINIMUM_LOCAL_PROMINENCE_SIGMA"] * 2)


def synthetic_recording():
    t = np.arange(ROWS) * DT
    df = pd.DataFrame({"Timestamp": (1000 + t).astype(np.int64), "PointerState": 0})
    acc = np.full(ROWS, 1.)
    for k in (300, 400, 120, 486, 560, 250, 700):
        acc[k] = 50.
    for zone in range(6):
        df[f"p_core->acc_psd[0][X][{zone}]"] = acc if zone else 999.   # zone 0 is ignored
    df["p_core->emg_psd[0][CH1][0]"] = 1.
    reports = [accepted(300, 2.), accepted(400, 1.04), accepted(120, 2.),            # 120 = warm-up
               Report(False, "dominance < 1.15", 480, 500, 476, 500, peak_index=486),
               Report(False, "no peak", 540, 570, 540, 575)]
    for r in reports:
        df.loc[r.press_index:r.release_index, "PointerState"] = 1
    out = df.copy()
    seed = np.zeros(ROWS, np.float32); ids = np.zeros(ROWS, np.int64)
    for j, k in enumerate((120, 300, 400), 1):
        ix = np.arange(k - 6, k + 7)
        seed[ix] = np.exp(-.5 * ((ix - k) / 2.) ** 2); ids[ix] = j
    out["regression"] = seed; out["tap_id"] = ids
    score = np.zeros(ROWS); ratio = np.zeros(ROWS)
    score[[250, 305, 700, 702]] = [8., 9., 7., 6.]     # 305 is inside a press cycle; 702 is too close to 700
    ratio[[250, 305, 700, 702]] = 2.
    out["label_total_rest_score"] = score; out["label_total_power_rest_ratio"] = ratio
    fake = SimpleNamespace(SCRIPT_VERSION="fake-v10", process_positive_file=lambda *a, **k: ({}, reports, 4, out), **GATES)
    return df, fake, seed, ids


def test_recording_groups_every_candidate(monkeypatch):
    df, fake, seed, ids = synthetic_recording()
    monkeypatch.setattr(VC, "_v10", lambda: fake)
    arrays, events = VC.recording(df, "/data/DATA_TAP/TAP/rec.csv", "TAP")
    by = {e["key"]: e for e in events}
    assert np.array_equal(arrays["seed"], seed) and np.array_equal(arrays["ids"], ids)
    # The tap inside the 1.1 s warm-up is never a candidate.
    assert sorted(by) == ["impact:1500", "impact:4200", "press:2880", "press:3240", "tap:1800", "tap:2400"]
    assert by["tap:1800"]["group"] == "v10_clear" and by["tap:2400"]["group"] == "v10_borderline"
    assert (by["tap:1800"]["lo"], by["tap:1800"]["hi"]) == (294, 306)
    # A rejected press: V10's own candidate peak, otherwise the strongest ACC impact in its search window.
    assert by["press:2880"]["group"] == "press_spread" and by["press:2880"]["anchor"] == 486
    assert by["press:3240"]["group"] == "press_other"
    assert by["press:3240"]["anchor"] == 560 and (by["press:3240"]["lo"], by["press:3240"]["hi"]) == (540, 575)
    # Impacts outside presses: 305 belongs to the press at 300 and 702 is within 100 ms of 700.
    assert by["impact:1500"]["anchor"] == 250 and by["impact:4200"]["anchor"] == 700
    assert by["impact:1500"]["group"] == "impact_no_press"
    assert all(e["t"] >= VC.WARMUP_MS for e in events)


def fake_events(sizes, kind="TAP"):
    ev = []
    for g, n in sizes.items():
        for i in range(n):
            key = f"{SHA}:{kind}:{g}:{i}"
            k = 200 + (i * 7) % 600
            ev.append(dict(key=key, order=VC._order(key), kind=kind, group=g, sha=SHA, anchor=k, lo=k - 3, hi=k + 3,
                           t=k * DT, subtype="tap", path="DATA_TAP/TAP/rec.csv", rows=ROWS, fold=1, reason="x"))
    return ev


def answer_pages(ev, oracle, limit=200):
    """Check page by page as the UI does; oracle(event) is the true answer."""
    ans, pages = {}, 0
    while pages < limit:
        s = VC.summarize(ev, ans)
        if s["next_group"] is None:
            return s, ans, pages
        g = next(g for g in s["groups"] if (g["kind"], g["group"]) == (s["next_group"]["kind"], s["next_group"]["group"]))
        by = {e["key"]: e for e in ev}
        for key in g["next_keys"]:
            ans[key] = oracle(by[key])
        pages += 1
    raise AssertionError("checking did not end")


def test_clean_groups_are_kept_and_bad_groups_left_out_within_the_page_cap():
    ev = fake_events({"v10_clear": 3000, "v10_borderline": 900, "press_other": 700, "impact_no_press": 500})
    rng = np.random.default_rng(1)
    truth = {e["key"]: (1 if rng.random() < .99 else 0) if e["group"] == "v10_clear" else
             (1 if rng.random() < .9 else 0) if e["group"] == "v10_borderline" else
             (1 if rng.random() < .6 else 0) if e["group"] == "press_other" else 0 for e in ev}
    s, ans, pages = answer_pages(ev, lambda e: truth[e["key"]])
    status = {g["group"]: g["status"] for g in s["groups"]}
    assert status["v10_clear"] == "kept" and status["impact_no_press"] == "kept"
    assert status["v10_borderline"] == "left out" and status["press_other"] == "left out"   # a mixed press group
    assert s["verified"] and pages <= 4 * VC.MAX_PAGES
    assert s["checks_done"] == pages * VC.PAGE
    # Every answered set is a prefix of the group's fixed random order.
    for g in s["groups"]:
        order = sorted((e for e in ev if e["group"] == g["group"]), key=lambda e: e["order"])
        assert all(e["key"] in ans for e in order[:g["checked"]])
    assert s["left_out_events"] == sum(g["unchecked"] for g in s["groups"] if g["status"] == "left out")


def test_unsure_counts_as_wrong_and_the_estimate_decides_after_eight_pages():
    ev = fake_events({"v10_clear": 2000})
    rank = {e["key"]: i for i, e in enumerate(sorted(ev, key=lambda e: e["order"]))}
    # One UNSURE in every 25 checks (4%): neither 95% bound settles within 8 pages, so the estimate decides.
    s, ans, pages = answer_pages(ev, lambda e: -1 if rank[e["key"]] % 25 == 12 else 1)
    g = s["groups"][0]
    assert pages == VC.MAX_PAGES and g["checked"] == VC.MAX_PAGES * VC.PAGE
    assert g["wrong"] == g["unsure"] == 4 and g["status"] == "kept"
    # The same share of NOT TAP answers in a V10 zero group counts as wrong only for TAP answers.
    ev0 = fake_events({"impact_no_press": 2000})
    rank0 = {e["key"]: i for i, e in enumerate(sorted(ev0, key=lambda e: e["order"]))}
    s0, _, _ = answer_pages(ev0, lambda e: 1 if rank0[e["key"]] % 4 == 0 else 0)
    assert s0["groups"][0]["status"] == "left out" and s0["groups"][0]["wrong"] == s0["groups"][0]["yes"]


def prepared(st, ev, seed=None, ids=None):
    folder = VC.root(st) / "rec"
    folder.mkdir(parents=True, exist_ok=True)
    t = np.arange(ROWS) * DT
    np.savez(folder / (SHA + ".npz"), t=t, timestamp=(1000 + t).astype(np.int64),
             seed=np.zeros(ROWS, np.float32) if seed is None else seed,
             ids=np.zeros(ROWS, np.int64) if ids is None else ids,
             acc=np.ones(ROWS, np.float32), emg=np.ones(ROWS, np.float32), pointer=np.zeros(ROWS, np.int8))
    E.atomic_json(VC.root(st) / "events.json", dict(policy=VC.POLICY, events=ev))
    E.atomic_json(VC.root(st) / "meta.json", dict(policy=VC.POLICY, v10_version="fake", events=len(ev),
                                                  recordings=[dict(sha=SHA, path="DATA_TAP/TAP/rec.csv", fold=1,
                                                                   kind="TAP", subtype="tap", rows=ROWS)]))


def test_answers_are_validated_idempotent_and_undoable(tmp_path):
    st = E.State(tmp_path)
    ev = fake_events({"v10_clear": 30})
    prepared(st, ev)
    key = ev[0]["key"]
    with pytest.raises(ValueError, match="Unknown event"):
        VC.save(st, [dict(key="nope", decision=1, request="req-00001")])
    for bad in (True, 2, None):
        with pytest.raises(ValueError, match="Decision"):
            VC.save(st, [dict(key=key, decision=bad, request="req-00002")])
    with pytest.raises(ValueError, match="request"):
        VC.save(st, [dict(key=key, decision=1, request="short")])
    VC.save(st, [dict(key=key, decision=1, request="req-00003")])
    VC.save(st, [dict(key=key, decision=1, request="req-00003")])           # retry of the same request
    with pytest.raises(ValueError, match="already used"):
        VC.save(st, [dict(key=key, decision=0, request="req-00003")])
    VC.save(st, [dict(key=key, decision=0, request="req-00004")])           # a new answer replaces the old
    assert VC.answers(st) == {key: 0}
    page = [dict(key=e["key"], decision=1, request=f"page-{i:05d}") for i, e in enumerate(ev[1:13])]
    VC.save(st, page)
    assert len(VC.answers(st)) == 13
    # Undo takes back the whole last saved page and says which group it came from.
    r = VC.undo(st)
    assert r["undone"] and r["count"] == 12 and (r["kind"], r["group"]) == ("TAP", "v10_clear")
    assert VC.answers(st) == {key: 0}
    assert VC.undo(st)["keys"] == [key] and VC.answers(st) == {}
    assert VC.undo(st) == dict(undone=False, count=0)


def test_training_annotations_follow_answers_and_never_mask_another_v10_event(tmp_path):
    st = E.State(tmp_path)
    seed = np.zeros(ROWS, np.float32); ids = np.zeros(ROWS, np.int64)
    for j, k in enumerate((300, 330), 1):
        ix = np.arange(k - 6, k + 7)
        seed[ix] = np.exp(-.5 * ((ix - k) / 2.) ** 2); ids[ix] = j
    base = dict(sha=SHA, kind="TAP", subtype="tap", path="DATA_TAP/TAP/rec.csv", rows=ROWS, fold=1, reason="x")
    ev = [dict(base, key=SHA + ":tap:1800", group="v10_clear", anchor=300, lo=294, hi=306),
          dict(base, key=SHA + ":tap:1980", group="v10_clear", anchor=330, lo=324, hi=336),
          # A rejected press whose search window spans both V10 taps.
          dict(base, key=SHA + ":press:1740", group="press_no_tap", anchor=316, lo=290, hi=340),
          dict(base, key=SHA + ":impact:3000", group="impact_no_press", anchor=500, lo=490, hi=510),
          dict(base, key=SHA + ":impact:3600", group="impact_no_press", anchor=600, lo=590, hi=610)]
    for e in ev:
        e.update(order=VC._order(e["key"]), t=e["anchor"] * DT)
    prepared(st, ev, seed, ids)
    VC.save(st, [dict(key=ev[0]["key"], decision=0, request="ann-00001"),      # V10 tap rejected
                 dict(key=ev[2]["key"], decision=-1, request="ann-00002"),     # unsure press
                 dict(key=ev[3]["key"], decision=1, request="ann-00003")])     # impact confirmed as TAP
    reviews, summary = VC.training_annotations(st)
    got = {(r["lo"], r["hi"], r["decision"]) for r in reviews[SHA]}
    # NO / YES are anchored at the event; UNSURE masks only rows outside both V10 spans.
    assert got == {(300, 300, 0), (500, 500, 1), (307, 323, -1)}
    assert summary["human_yes"] == 1 and summary["human_no"] == 1 and summary["human_unsure"] == 1
    y, w, _, stats = CT.build(np.arange(ROWS) * DT, seed, ids, reviews[SHA], "TAP", None)
    assert np.all(y[294:307] == 0) and np.all(w[294:307] == 3)               # rejected V10 tap
    assert y[330] == pytest.approx(1.) and w[330] > 0                         # untouched V10 tap
    assert np.all(w[307:324] == 0)                                            # unsure, no weight
    assert y[500] == 1. and w[500] == 3. and 0 < y[502] < 1                   # V10-shaped human TAP profile
    assert y[600] == 0 and w[600] > 0                                         # unchecked impact keeps V10 zero


def test_left_out_groups_get_weight_zero(tmp_path):
    st = E.State(tmp_path)
    ev = fake_events({"press_no_tap": 40})
    prepared(st, ev)
    first = sorted(ev, key=lambda e: e["order"])[:VC.PAGE]
    VC.save(st, [dict(key=e["key"], decision=1 if i % 3 else 0, request=f"left-{i:05d}") for i, e in enumerate(first)])
    s = VC.status(st)
    assert s["groups"][0]["status"] == "left out" and s["verified"]
    reviews, summary = VC.training_annotations(st)
    left = [r for r in reviews[SHA] if r["source"] == "left_out"]
    assert len(left) == 40 - VC.PAGE and all(r["decision"] == -1 and r["reason"] == "LEFT_OUT" for r in left)
    assert summary["left_out_events"] == 40 - VC.PAGE


def test_api_needs_no_session_and_gates_training(tmp_path, monkeypatch):
    st = E.State(tmp_path); st.set("scan_complete", True)
    started = []
    monkeypatch.setattr(W.Jobs, "start", lambda self, action, settings=None: started.append((action, settings)) or {"started": action})
    monkeypatch.setattr(W.Jobs, "busy", lambda self: False)
    with TestClient(W.create_app(st, "", no_auth=True)) as c:
        page = c.get("/v10-check").text
        assert "const OPEN_ACCESS = true;" in page and "sessionSelect" not in page and 'type="password"' not in page
        s = c.get("/api/v10-check/status").json()
        assert s["check"]["prepared"] is False and s["model"] is None
        assert c.post("/api/v10-check/train", json={"trials": 2}).status_code == 409
        assert c.post("/api/v10-check/prepare", json={}).json() == {"started": "v10_check"}
        ev = fake_events({"v10_clear": 60, "impact_no_press": 30})
        prepared(st, ev)
        p = c.get("/api/v10-check/page").json()
        assert len(p["items"]) == VC.PAGE and p["group"] == "v10_clear"
        assert {"t", "acc", "emg", "pointer"} <= set(p["items"][0])
        assert c.post("/api/v10-check/train", json={"trials": 2}).status_code == 409   # not verified yet
        for _ in range(20):
            p = c.get("/api/v10-check/page").json()
            if not p["items"]:
                break
            r = c.post("/api/v10-check/answers", json={"items": [
                dict(key=it["key"], decision=1 if p["group"] == "v10_clear" else 0, request=f"r-{it['key'][-12:]}-{_}")
                for it in p["items"]]})
            assert r.status_code == 200, r.text
        assert c.get("/api/v10-check/status").json()["check"]["verified"]
        assert c.post("/api/v10-check/answers", json={"items": [dict(key="x" * 20, decision=2, request="r-000000")]}).status_code == 422
        assert c.post("/api/v10-check/train", json={"trials": 2}).json() == {"started": "regression"}
        assert started[-1] == ("regression", {"v10_check": True, "trials": 2, "budget_kib": 14})
        assert c.post("/api/v10-check/train", json={"trials": 2, "budget_kib": 101}).status_code == 422
        assert c.post("/api/v10-check/train", json={"trials": 2, "budget_kib": 100}).status_code == 200
        assert started[-1][1]["budget_kib"] == 100
        assert c.post("/api/v10-check/undo", json={}).json()["undone"] is True
        assert c.get("/api/v10-check/models/20261216-120000-1/TAP_EVENT.h").status_code == 404


def test_token_mode_still_protects_the_api(tmp_path):
    st = E.State(tmp_path)
    with TestClient(W.create_app(st, "secret")) as c:
        assert c.get("/api/v10-check/status").status_code == 401
        assert c.get("/api/v10-check/status", headers={"Authorization": "Bearer secret"}).status_code == 200


def test_local_mode_refuses_foreign_host_names(tmp_path):
    st = E.State(tmp_path)
    app = LocalHostOnly(W.create_app(st, "", no_auth=True), 8765)
    with TestClient(app, base_url="http://127.0.0.1:8765") as c:
        assert c.get("/api/v10-check/status").status_code == 200
        assert c.get("/api/v10-check/status", headers={"Host": "localhost:8765"}).status_code == 200
        assert c.get("/api/v10-check/status", headers={"Host": "[::1]:8765"}).status_code == 200
        bad = c.get("/api/v10-check/status", headers={"Host": "attacker.example:8765"})
        assert bad.status_code == 421 and "127.0.0.1:8765" in bad.text


def test_every_exported_candidate_is_listed_and_downloadable(tmp_path, monkeypatch):
    from event_workstation import student as REG
    st = E.State(tmp_path)
    run = "20261216-090000-1"
    folder = st.path / "students" / run
    rows = []
    for rank, (recall, fp, caps) in enumerate(((.47, .4, True), (.74, 2.5, False)), 1):
        (folder / f"rank_{rank:02d}").mkdir(parents=True)
        (folder / f"rank_{rank:02d}" / "TAP_EVENT.h").write_text(f"// rank {rank}\n")
        rows.append(dict(rank=rank, folder=f"rank_{rank:02d}", trial=rank * 3, model=f"m{rank}", passes_caps=caps,
                         size_bytes=50000, status="x",
                         nominal=dict(recall=recall, double_both=.5, by_kind=dict(finger=dict(fp_min=fp), normal=dict(recall=recall))),
                         placement=dict(recall=recall - .02, by_kind=dict(finger=dict(fp_min=fp / 2)))))
    (folder / "TAP_EVENT.h").write_text("// winner\n")
    E.atomic_json(folder / "report.json", dict(pipeline=REG.V10_CHECK_POLICY, winner=rows[0], selected_models=rows,
                                               budget_bytes=100 * 1024, search=dict(requested_trials=30, completed_trials=30)))
    st.set("latest_student", run)
    monkeypatch.setattr(W.Jobs, "busy", lambda self: False)
    with TestClient(W.create_app(st, "", no_auth=True)) as c:
        model = c.get("/api/v10-check/status").json()["model"]
        assert model["budget_bytes"] == 100 * 1024 and model["trials_completed"] == 30
        cand = model["candidates"]
        assert [x["rank"] for x in cand] == [1, 2] and cand[1]["recall"] == .74
        assert cand[1]["worst_false_per_min"] == 2.5 and cand[1]["passes_caps"] is False
        r = c.get(f"/api/v10-check/models/{run}/rank/2/TAP_EVENT.h")
        assert r.status_code == 200 and r.text == "// rank 2\n"
        assert c.get(f"/api/v10-check/models/{run}/rank/3/TAP_EVENT.h").status_code == 404
        assert c.get(f"/api/v10-check/models/{run}/rank/2/model.joblib").status_code == 404


def test_trainer_rejects_an_invalid_budget(tmp_path):
    from event_workstation import student as REG
    st = E.State(tmp_path); st.set("scan_complete", True)
    for bad in (2, 101, True, 14.5):
        with pytest.raises(ValueError, match="budget"):
            REG.train(st, {"v10_check": True, "trials": 1, "budget_kib": bad})


def test_press_reasons_split_into_sub_groups():
    assert VC.press_group("dominance<1.15") == "press_spread"
    assert VC.press_group("dominance<1.15;swipe_dominance<1.25") == "press_spread"
    assert VC.press_group("dominant_rest_ratio<1.5;dominant_rest_score<6;total_rest_ratio<1.2;total_r") == "press_weak"
    assert VC.press_group("dominance<1.15;swipe_dominant_score<8") == "press_weak"
    assert VC.press_group("press_phase<8") == "press_short"
    assert VC.press_group("swipe_impact_width>12") == "press_other"
    assert VC.press_group("") == "press_other" and VC.press_group(None) == "press_other"


def test_a_press_group_of_taps_becomes_tap_by_sample(tmp_path):
    st = E.State(tmp_path)
    ev = fake_events({"press_no_tap": 200})
    for e in ev:
        e["reason"] = "dominance<1.15"               # prepared before the sub-groups existed
    prepared(st, ev)
    order = sorted(ev, key=lambda e: e["order"])
    i = 0
    while True:
        g = VC.status(st)["groups"][0]
        if g["status"] != "checking":
            break
        page = order[i:i + VC.PAGE]
        VC.save(st, [dict(key=e["key"], decision=1, request=f"flip-{n:03d}-{i:04d}") for n, e in enumerate(page)])
        i += VC.PAGE
    assert g["group"] == "press_spread" and g["status"] == "TAP" and g["checked"] == 48
    s = VC.status(st)
    assert s["verified"] and s["tap_by_sample_events"] == 200 - 48
    reviews, summary = VC.training_annotations(st)
    group_taps = [r for r in reviews[SHA] if r["source"] == "group_tap"]
    assert len(group_taps) == 152 and all(r["decision"] == 1 and r["weight"] == 1. for r in group_taps)
    assert summary["tap_by_sample_events"] == 152 and summary["human_yes"] == 48
    y, w, _, stats = CT.build(np.arange(ROWS) * DT, np.zeros(ROWS, np.float32), np.zeros(ROWS, np.int64),
                              reviews[SHA], "TAP", None)
    k = group_taps[0]["lo"]
    human = next(r for r in reviews[SHA] if r["source"] == "human")["lo"]
    assert y[k] == 1. and w[k] == 1. and y[human] == 1. and w[human] == 3.
    assert stats["human_v2_usable"] == 200
    # One NOT TAP among the first page keeps it checking; a mixed group is left out.
    st2 = E.State(tmp_path / "mixed")
    prepared(st2, ev)
    VC.save(st2, [dict(key=e["key"], decision=1 if n % 2 else 0, request=f"mix-{n:05d}") for n, e in enumerate(order[:12])])
    assert VC.status(st2)["groups"][0]["status"] == "left out"
