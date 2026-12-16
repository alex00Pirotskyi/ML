import numpy as np
from fastapi.testclient import TestClient

from event_workstation import continuous_tap as CT
from event_workstation import engine as E, simple_web as W
from event_workstation import smart_check as SC
from event_workstation import tap_score_v2 as V

ROWS = 2000
DT = 4.4


def tap_arrays(taps, missed=(), support=None):
    """V10 events at the given rows (5-row spans), teacher score with the given support per event,
    plus teacher-only peaks at `missed` rows."""
    t = np.arange(ROWS) * DT
    seed = np.zeros(ROWS, np.float32); ids = np.zeros(ROWS, np.int64); score = np.zeros(ROWS, np.float32)
    for j, k in enumerate(taps, 1):
        ids[k - 2:k + 3] = j
        seed[k - 2:k + 3] = [.3, .7, 1., .7, .3]
        s = 1. if support is None else support[j - 1]
        score[k - 1:k + 2] = s
    for k in missed:
        score[k - 1:k + 2] = [.6, .95, .6]
    return t, seed, ids, score


def test_events_cover_v10_identities_and_teacher_only_peaks():
    t, seed, ids, score = tap_arrays([400, 800, 1200, 100], missed=[1600], support=[.95, .6, .2, 1.])
    ev = SC.recording_events(t, seed, ids, score)
    v10 = [e for e in ev if e["v10"]]
    # The tap at row 100 is inside the 1100 ms warm-up that training never uses.
    assert sorted(e["anchor"] for e in v10) == [400, 800, 1200]
    assert {e["anchor"]: e["group"] for e in v10} == {400: "auto_agree", 800: "auto_unsure", 1200: "auto_disagree"}
    missed = [e for e in ev if not e["v10"]]
    assert [(e["anchor"], e["group"]) for e in missed] == [(1600, "missed_strong")]
    # V10 events keep their whole identity span for later masking.
    assert all(e["hi"] - e["lo"] == 4 for e in v10)


def fake_events(n_agree=400, n_disagree=60, kind="TAP"):
    ev = []
    for g, n in (("auto_agree", n_agree), ("auto_disagree", n_disagree), ("missed_strong", 30)):
        for i in range(n):
            key = f"{kind}:{g}:{i}"
            ev.append(dict(key=key, order=SC._order(key), kind=kind, group=g, sha="0" * 64, anchor=i, lo=i, hi=i,
                           v10=g.startswith("auto"), support=.9, t=0., subtype="", path="x", rows=1))
    return ev


def test_first_pages_cover_every_group_then_bound_decides():
    ev = fake_events()
    s = SC.summarize(ev, {})
    assert not s["verified"]
    # The largest unchecked automatic group is checked first.
    assert s["next_group"] == dict(kind="TAP", group="auto_agree")
    order = sorted((e for e in ev if e["group"] == "auto_agree"), key=lambda e: e["order"])
    answers = {e["key"]: 1 for e in order[:SC.PAGE]}
    s = SC.summarize(ev, answers)
    assert s["next_group"] == dict(kind="TAP", group="auto_disagree")
    g = next(x for x in s["groups"] if x["group"] == "auto_agree")
    # One clean page is not enough to promise <= 5% wrong, so the group stays open.
    assert g["checked"] == SC.PAGE and g["wrong"] == 0 and g["status"] == "checking"


def test_every_group_is_decided_within_the_page_limit():
    ev = fake_events(n_agree=2000)
    agree = sorted((e for e in ev if e["group"] == "auto_agree"), key=lambda e: e["order"])
    # 7% wrong is too close to 5% to be sure either way: the page limit makes the estimate decide.
    answers = {e["key"]: (0 if i % 14 == 0 else 1) for i, e in enumerate(agree[:SC.MAX_PAGES * SC.PAGE])}
    g = next(x for x in SC.summarize(ev, answers)["groups"] if x["group"] == "auto_agree")
    assert g["status"] == "left out" and g["checked"] == SC.MAX_PAGES * SC.PAGE
    answers = {e["key"]: (0 if i % 30 == 0 else 1) for i, e in enumerate(agree[:SC.MAX_PAGES * SC.PAGE])}
    g = next(x for x in SC.summarize(ev, answers)["groups"] if x["group"] == "auto_agree")
    assert g["status"] == "kept"


def test_answers_out_of_random_order_do_not_count_as_the_sample():
    ev = fake_events()
    order = sorted((e for e in ev if e["group"] == "auto_agree"), key=lambda e: e["order"])
    # A targeted review of the 20th event (for example from the old per-recording queue) is a known label,
    # but the random sample only grows from the start of the fixed order.
    s = SC.summarize(ev, {order[19]["key"]: 0})
    g = next(x for x in s["groups"] if x["group"] == "auto_agree")
    assert g["checked"] == 0 and g["answered"] == 1 and g["unchecked"] == len(order) - 1


def test_bad_group_is_left_out_and_good_labels_verify():
    ev = fake_events()
    agree = sorted((e for e in ev if e["group"] == "auto_agree"), key=lambda e: e["order"])
    bad = sorted((e for e in ev if e["group"] == "auto_disagree"), key=lambda e: e["order"])
    answers = {e["key"]: 1 for e in agree[:150]}
    answers.update({e["key"]: (0 if i % 2 else 1) for i, e in enumerate(bad[:SC.PAGE])})
    s = SC.summarize(ev, answers)
    g = {x["group"]: x for x in s["groups"]}
    assert g["auto_disagree"]["status"] == "left out"
    assert g["auto_agree"]["status"] == "kept"
    assert s["verified"], s["wrong_upper_share"]
    # Missed-TAP groups are optional: they never block verification.
    assert g["missed_strong"]["status"] == "optional" and g["missed_strong"]["checked"] == 0


def write_run(st, sid, recordings, run="20261216-100000-bbbbbbbbbbbb"):
    folder = V.root(st) / "runs" / run
    (folder / "scores").mkdir(parents=True)
    rows = []
    for i, (kind, arrays) in enumerate(recordings, 1):
        sha = f"{i:064x}"
        t, seed, ids, score = arrays
        np.savez_compressed(folder / "scores" / (sha + ".npz"), t=t.astype(np.float32),
                            timestamp=np.arange(ROWS, dtype=np.int64) * 4 + 1000, baseline=seed, tap_id=ids,
                            score=score, acc=np.zeros((3, ROWS), np.float32), emg=np.zeros((3, ROWS), np.float32))
        rows.append(dict(sha=sha, path=f"DATA_TAP/{kind}/rec{i}.csv", fold=1 + i % 3, kind=kind, source_kind=kind,
                         subtype=kind.lower(), quality="checked", rows=ROWS, score_available=True,
                         validation_original=False))
    data = dict(policy=V.POLICY, score_target_policy=CT.POLICY, run=run, session_id=sid, review_revision=0,
                recordings=rows, development_recordings=len(rows), validation_recordings=0, score_recordings=len(rows))
    E.atomic_json(folder / "manifest.json", data)
    E.atomic_json(V.root(st) / "latest.json", dict(policy=V.POLICY, run=run, session_id=sid))
    return run, rows


def test_pages_save_ordinary_v2_reviews_and_left_out_groups_become_uncertain(tmp_path, monkeypatch):
    st = E.State(tmp_path)
    sid = V.create_session(st, "Smart check")["id"]
    taps = list(range(300, 1900, 50))                       # 32 taps per recording
    weak = [.2] * len(taps)
    run, rows = write_run(st, sid, [("TAP", tap_arrays(taps)), ("TAP", tap_arrays(taps, support=weak)),
                                    ("SWIPE", tap_arrays(taps))])
    monkeypatch.setattr(SC, "_pointer", lambda e: None)
    page = SC.page(st, sid)
    assert len(page["items"]) == SC.PAGE and page["group"] == "auto_agree"
    assert {"t", "acc", "emg", "anchor"} <= set(page["items"][0])
    SC.answer(st, sid, run, [dict(key=it["key"], decision=1, request="req-" + it["key"][-12:] + "-a")
                             for it in page["items"]])
    reviews = V._all_reviews(st, sid)
    assert len(reviews) == SC.PAGE and all(r["decision"] == 1 and r["lo"] == r["hi"] for r in reviews)
    status = SC.status(st, sid)
    assert status["checks_done"] == SC.PAGE and status["scores_stale"]
    # Reject most of the weak group: it is left out and its other events get UNCERTAIN at training time.
    for _ in range(3):
        page = SC.page(st, sid, group="auto_disagree", kind="TAP")
        if not page["items"]:
            break
        SC.answer(st, sid, run, [dict(key=it["key"], decision=0, request="rej-" + it["key"][-12:] + "-b")
                                 for it in page["items"]])
        if any(g["group"] == "auto_disagree" and g["status"] == "left out" for g in SC.status(st, sid)["groups"]):
            break
    policy = SC.policy_reviews(st, sid, run)
    assert "TAP:auto_disagree" in policy["summary"]["left_out_groups"]
    masked = [r for group in policy["reviews"].values() for r in group]
    assert masked and all(r["decision"] == -1 and r["source"] == SC.POLICY for r in masked)
    # Masks never cover an answered event, and continuous_tap.build accepts them.
    answered = {int(r["lo"]) for r in V._all_reviews(st, sid) if r["sha"] == rows[1]["sha"]}
    weak_masks = policy["reviews"][rows[1]["sha"]]
    assert not any(m["lo"] <= a <= m["hi"] for m in weak_masks for a in answered)
    t, seed, ids, score = tap_arrays(taps, support=weak)
    y, w, _, stats = CT.build(t, seed, ids, V._all_reviews(st, sid, rows[1]["sha"]) + weak_masks, "TAP", score)
    for m in weak_masks:
        assert np.all(w[m["lo"]:m["hi"] + 1] == 0)
    assert stats["human_no"] > 0


def test_check_api(tmp_path, monkeypatch):
    st = E.State(tmp_path)
    sid = V.create_session(st, "API check")["id"]
    run, _ = write_run(st, sid, [("TAP", tap_arrays(list(range(300, 1900, 50))))])
    monkeypatch.setattr(SC, "_pointer", lambda e: None)
    monkeypatch.setattr(W.Jobs, "status", lambda self: {"status": "idle"})
    monkeypatch.setattr(W.Jobs, "busy", lambda self: False)
    with TestClient(W.create_app(st, "secret")) as c:
        assert "Label check" in c.get("/tap-score-v2/check").text
        assert c.get("/api/tap-score-v2/check/status", params=dict(session_id=sid)).status_code == 401
        auth = {"Authorization": "Bearer secret"}
        s = c.get("/api/tap-score-v2/check/status", params=dict(session_id=sid), headers=auth)
        assert s.status_code == 200, s.text
        page = c.get("/api/tap-score-v2/check/page", params=dict(session_id=sid), headers=auth).json()
        items = [dict(key=it["key"], decision=1, request="api-" + it["key"][-10:] + "-x") for it in page["items"]]
        r = c.post("/api/tap-score-v2/check/answers", headers=auth, json=dict(session_id=sid, run=run, items=items))
        assert r.status_code == 200, r.text
        assert r.json()["status"]["checks_done"] == len(items)
        bad = c.post("/api/tap-score-v2/check/answers", headers=auth,
                     json=dict(session_id=sid, run=run, items=[dict(key=items[0]["key"], decision=2, request="bad-request-1")]))
        assert bad.status_code == 422


def test_groups_stay_fixed_when_scores_are_regenerated(tmp_path, monkeypatch):
    st = E.State(tmp_path)
    sid = V.create_session(st, "Fixed groups")["id"]
    taps = list(range(300, 1900, 50))
    run, rows = write_run(st, sid, [("TAP", tap_arrays(taps))])
    monkeypatch.setattr(SC, "_pointer", lambda e: None)
    page = SC.page(st, sid)
    SC.answer(st, sid, run, [dict(key=it["key"], decision=1, request="fix-" + it["key"][-12:] + "-a")
                             for it in page["items"]])
    before = {(g["kind"], g["group"]): g["checked"] for g in SC.status(st, sid)["groups"]}
    # New scores where the teacher doubts every tap: every event would move to auto_disagree.
    run2, _ = write_run(st, sid, [("TAP", tap_arrays(taps, support=[.1] * len(taps)))],
                        run="20261216-110000-cccccccccccc")
    s = SC.status(st, sid)
    assert s["grouping_run"] == run and s["run"] == run2
    assert {(g["kind"], g["group"]): g["checked"] for g in s["groups"]} == before
    # The next answers are saved against the latest scores, as V2 requires.
    page = SC.page(st, sid)
    assert page["run"] == run2 and page["items"]
    SC.answer(st, sid, run2, [dict(key=page["items"][0]["key"], decision=1, request="fix-second-0001")])
    assert SC.status(st, sid)["checks_done"] == SC.PAGE + 1


def test_training_requires_a_finished_label_check(tmp_path, monkeypatch):
    st = E.State(tmp_path)
    sid = V.create_session(st, "Gate")["id"]
    run, _ = write_run(st, sid, [("TAP", tap_arrays(list(range(300, 1900, 50))))])
    monkeypatch.setattr(SC, "_pointer", lambda e: None)
    monkeypatch.setattr(V, "regression_training_gate", lambda *a, **k: {})
    started = []
    monkeypatch.setattr(W.Jobs, "start", lambda self, action, settings=None: started.append(action) or {"started": action})
    monkeypatch.setattr(W.Jobs, "status", lambda self: {"status": "idle"})
    monkeypatch.setattr(W.Jobs, "busy", lambda self: False)
    with TestClient(W.create_app(st, "", no_auth=True)) as c:
        r = c.post("/api/tap-score-v2/train", json={"session_id": sid, "trials_per_family": 5})
        assert r.status_code == 409 and "Label check not finished" in r.json()["detail"]
        for i in range(10):
            page = SC.page(st, sid)
            if not page["items"]:
                break
            SC.answer(st, sid, run, [dict(key=it["key"], decision=1, request=f"gate-{i}-" + it["key"][-12:])
                                     for it in page["items"]])
        assert SC.status(st, sid)["verified"]
        r = c.post("/api/tap-score-v2/train", json={"session_id": sid, "trials_per_family": 5})
        assert r.status_code == 200, r.text
        assert started == ["regression"]
