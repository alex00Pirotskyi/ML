"""V10 contact labeling. These tests use only small synthetic recordings."""
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from event_workstation import engine as E, selflearn as M, simple_web as W
from event_workstation import tap_contacts as C


def plan(y, scores, *, other=None, seed=None, power=None, t=None, strict=False):
    n = len(y)
    state, data = C.plan(y, np.asarray(y) == 1 if seed is None else seed,
                         scores, scores if other is None else other,
                         np.arange(n)*4.4 if t is None else t,
                         np.ones(n) if power is None else power, strict=strict)
    return C.project(state, [], C.metadata(data))


def test_one_contact_absorbs_disputed_shoulders_without_training_on_them():
    y = [0, 0, -1, 1, 1, 1, -1, 0, 0]
    a = [0, .26, .63, .81, .99, .82, .61, .21, 0]
    v = plan(y, a)
    assert not v.pending
    assert v.state.tolist() == [0, -1, -1, 1, 1, 1, -1, -1, 0]
    assert np.flatnonzero(v.ignored).tolist() == [1, 2, 6, 7]
    assert not v.promoted.any()
    assert len(v.events) == 1


def test_offset_votes_and_one_smooth_impact_are_one_question():
    # A narrow score dropout and the learned peak arriving after the
    # teacher previously produced two or three questions for one contact.
    a = [.8, .91, .06, .08, .54]
    b = [.05, .06, .09, .83, .03]
    v = plan([-1, -1, 0, -1, -1], a, other=b, power=[6, 6.2, 6.3, 6.2, 6])
    assert len(v.pending) == 1
    assert (v.pending[0]["lo"], v.pending[0]["hi"]) == (0, 4)
    assert (v.state == -1).all()


def test_valley_separates_second_tap_and_one_sided_rebound():
    y = [1, 1, -1, -1, -1, -1, -1]
    a = [.99, .91, .62, .22, .46, .82, .91]
    b = [.98, .90, .61, .19, .18, .17, .12]
    for reverse in (False, True):
        d = slice(None, None, -1 if reverse else 1)
        view = plan(y[d], a[d], other=b[d], power=[8, 7, 6, 4, 5, 7, 8][d])
        assert len(view.events) == 2
        assert len(view.pending) == 1 and view.pending[0]["reason"] == "neighbor"
        assert view.state[d].tolist() == [1, 1, -1, -1, -1, -1, -1]
        assert view.events[0]["hi"] < 3 < view.events[1]["lo"]


def test_two_v10_seeds_never_fuse_on_a_model_plateau():
    v = plan([1, 1, -1, 1, 1], [.99]*5)
    assert len(v.events) == 2
    assert v.state.tolist() == [1, 1, -1, 1, 1]


def test_gap_breaks_a_contact_even_if_both_models_stay_high():
    v = plan([-1]*5, [.8]*5, t=[0, 1, 95, 100, 100])
    assert [(e["lo"], e["hi"]) for e in v.events] == [(0, 1), (2, 4)]
    with pytest.raises(ValueError, match="gap"):
        C.check_answer(v, np.array([0, 1, 95, 100, 100]), 0, 4, 2, 0, [])
    assert len(plan([-1]*3, [.9]*3, t=[120, 124, 0]).events) == 2


def test_motion_rule_and_nine_sample_limit():
    v = plan([1, -1, -1], [.99, .97, .96])
    assert v.state.tolist() == [1, -1, -1]
    motion = plan([1, -1, -1], [.99, .97, .96], strict=True)
    assert motion.state.tolist() == [1, -1, -1]
    assert not motion.pending
    assert len(plan([1]*3, [.8]*3, strict=True).pending) == 1
    long = plan([1]*20, [.99]*20)
    assert np.count_nonzero(long.state == 1) == 9
    assert long.ignored.sum() == 11
    with pytest.raises(ValueError, match="nine"):
        C.check_answer(long, np.arange(20), 0, 19, 5, 1, [(0, 11)])


def test_removed_seed_stays_reviewable_and_invalid_scores_fail_closed():
    v = plan([0, 0, 0], [0, 0, 0], seed=[0, 1, 0])
    assert v.state.tolist() == [0, -1, 0]
    assert v.pending[0]["reason"] == "weak_seed"
    with pytest.raises(ValueError, match="Invalid"):
        plan([1], [np.nan])
    with pytest.raises(ValueError, match="align"):
        plan([1], [.5, .8])


def fixture_state(tmp_path, monkeypatch):
    st = E.State(tmp_path)
    run = "20261216-130001-42"
    folder = st.path/"selflearn"/run
    (folder/"labels").mkdir(parents=True)
    records = []
    for fold, kind in [(1, "SWIPE"), (2, "TAP"), (3, "FINGER"), (4, "TAP")]:
        raw = f"source-{fold}".encode()
        sha = E.digest(raw)
        path = f"DATA_TAP/{kind}/{fold}.csv"
        src = tmp_path/path
        src.parent.mkdir(parents=True, exist_ok=True)
        src.write_bytes(raw)
        row = dict(sha=sha, fold=fold, kind=kind, rows=10, path=path,
                   subtype=kind.lower(), validation_original=fold == 4)
        records.append((SimpleNamespace(category=kind, rel=path), row))
        seed = np.zeros(10, np.int8)
        t = np.arange(10)*4
        a = np.array([0, .2, .6, .82, .93, .67, .21, 0, 0, 0])
        extra = {}
        if kind == "FINGER":
            state = seed
        elif fold == 4:
            seed[2:5] = 1
            state = seed
        else:
            state, extra = C.plan([0, 0, -1, -1, -1, -1, 0, 0, 0, 0],
                                  seed, a, a, t, a, strict=fold == 1)
            extra.update(contact_acc=np.tile(a, (3, 1)), contact_emg=np.tile(a, (3, 1)),
                         contact_pointer=seed)
        np.savez(folder/"labels"/(sha+".npz"), state=state, automatic_state=state,
                 t=t, original=seed, ml_prob_initial=a, ml_prob=a, **extra)
    E.atomic_json(folder/"manifest.json", [r for _, r in records])
    E.atomic_json(folder.parent/"latest.json", dict(run=run, files=4, policy=M.POLICY, contacts=C.POLICY))
    monkeypatch.setattr(E, "data_path", lambda rel: tmp_path/rel)
    monkeypatch.setattr(M.BF.B, "_rel", lambda rec: rec.rel)
    return st, run, records


def test_real_endpoints_one_click_snapshot_defer_training_and_undo(tmp_path, monkeypatch):
    st, run, records = fixture_state(tmp_path, monkeypatch)
    jobs = []
    monkeypatch.setattr(W.Jobs, "start", lambda self, name, settings: jobs.append((name, settings)))
    with TestClient(W.create_app(st, "", no_auth=True, tap_only=True)) as c:
        html = c.get("/").text
        assert "TAP center" in html and "Revisit unsure" in html
        for route in ["/tap-score-v2", "/muscle-activity", "/fit-check"]:
            assert c.get(route).status_code == 404
        rows = c.get("/api/recordings", params={"run":run}).json()["recordings"]
        assert {r["kind"] for r in rows} == {"TAP", "SWIPE"}
        cid = "c"*32
        sid = c.post("/api/start", json={"name":"Test","client_id":cid}).json()["session"]["id"]
        base = dict(client_id=cid, session_id=sid, run=run)
        sha = records[0][1]["sha"]
        url = f"/api/plot/{sha}?run={run}"
        assert c.post("/api/claim", json=dict(base, sha=sha, automatic=False)).is_success
        body = dict(base, sha=sha, row_index=4, lo=1, hi=6, decision=1,
                    positive=[[3, 5]], request="first")
        assert c.post("/api/review", json=dict(body, hi=9)).status_code == 409
        answer = c.post("/api/review", json=body).json()
        assert answer["gate"]["review_regions"] == 1
        assert answer["gate"]["boundary_rows"] == 3
        assert c.post("/api/review", json=body).json()["revision"] == 1
        expected = [0, -1, -1, 1, 1, 1, -1, 0, 0, 0]
        assert c.get(url).json()["state"] == expected
        assert c.post("/api/auto-label", json=dict(base, sha=sha)).status_code == 409
        assert c.post("/api/train", json=base).status_code == 409
        assert c.post("/api/train", json=dict(base, allow_unresolved=True,
                      trials_per_family=12, budget_kib=14)).is_success
        assert jobs == [("train",dict(selflearn=True, confirm=True, allow_unresolved=True,
                                       trials_per_family=12, budget_kib=14))]
        out = tmp_path/"labels"
        _, stats = M.copy_labels(st, records, out, allow_unresolved=True)
        assert np.load(out/"SWIPE"/"1.csv.npy").tolist() == expected
        assert np.flatnonzero(np.load(out/"SWIPE"/"1.csv.zone.npy")).tolist() == [3, 4, 5]
        assert stats[0]["contact_answers"][0]["row"] == 4
        assert not np.load(out/"FINGER"/"3.csv.npy").any()
        assert np.load(out/"TAP"/"4.csv.npy").tolist() == [0,0,1,1,1,0,0,0,0,0]
        assert c.get("/api/plot/"+records[-1][1]["sha"],params={"run":run}).status_code == 409
        defer = dict(body, decision=-1, positive=[], request="second")
        assert c.post("/api/review", json=defer).json()["gate"]["deferred"] == [dict(sha=sha,row=4)]
        assert c.get(url).json()["pending"] == []
        no = dict(body, decision=0, positive=[], request="third")
        assert c.post("/api/review", json=no).json()["gate"]["deferred"] == []
        assert c.get(url).json()["state"] == [0]*10
        for _ in range(2):
            assert c.post("/api/undo", json=base).is_success
        assert c.get(url).json()["state"] == expected
        assert c.post("/api/undo", json=base).json()["gate"]["review_regions"] == 2


def test_contact_decision_survives_a_new_round_without_filling_shoulders():
    a = np.array([.1,.8,.93,.82,.25])
    auto, extras = C.plan([0, 1, 1, 1, 0], [0, 1, 1, 1, 0], a, a, np.arange(5), a)
    review = dict(lo=1, hi=3, contact_peak=2, positive=[[2,2]], decision=1)
    v = C.project(auto, [review], C.metadata(extras))
    assert v.state.tolist() == [0, -1, 1, -1, -1]
    assert v.ignored.tolist() == [False, True, False, True, True]
    assert len(v.events) == 1 and not v.pending
    assert v.events[0]["source"] == "human"


def test_user_split_separates_both_answers_and_undo_restores_one_question(tmp_path, monkeypatch):
    st, run, records = fixture_state(tmp_path, monkeypatch)
    with TestClient(W.create_app(st, "", no_auth=True, tap_only=True)) as c:
        cid = "d"*32
        sid = c.post("/api/start", json={"name":"Split","client_id":cid}).json()["session"]["id"]
        base = dict(client_id=cid, session_id=sid, run=run, sha=records[1][1]["sha"])
        url = f"/api/plot/{base['sha']}?run={run}"
        assert c.post("/api/claim", json=base).is_success
        edit = dict(base, lo=1, hi=6, decision=-1, split=True, row_index=3, request="cut")
        assert c.post("/api/review", json=dict(edit, row_index=1)).status_code == 409
        g = c.post("/api/review", json=edit).json()["gate"]
        assert g["review_regions"] == 3 and g["deferred"] == []
        plot = c.get(url).json()
        assert plot["separators"] == [3]
        assert [(e["lo"],e["hi"]) for e in plot["events"]] == [(1,2),(4,6)]
        assert c.post("/api/review", json=dict(base, lo=3, hi=3, decision=0, row_index=3,
                      request="invalid")).status_code == 409
        for e, decision in zip(plot["events"], [1,0]):
            answer = dict(base, lo=e["lo"], hi=e["hi"], decision=decision, row_index=e["row"],
                          positive=[[2,2]] if decision else [], request=str(decision))
            assert c.post("/api/review", json=answer).is_success
        expected = [0, -1, 1, -1, 0, 0, 0, 0, 0, 0]
        assert c.get(url).json()["state"] == expected
        out = tmp_path/"labels"
        _, stats = M.copy_labels(st, records, out, allow_unresolved=True)
        assert np.load(out/"TAP"/"2.csv.npy").tolist() == expected
        assert stats[1]["contact_separators"] == [3]
        assert len(stats[1]["contact_answers"]) == 2
        for _ in range(3):
            assert c.post("/api/undo", json=base).is_success
        restored = c.get(url).json()
        assert not restored["separators"] and len(restored["pending"]) == 1


def test_same_tap_is_an_exclusion_and_reappears_if_its_anchor_is_rejected(tmp_path, monkeypatch):
    import json
    st, run, records = fixture_state(tmp_path, monkeypatch)
    sha = records[0][1]["sha"]
    path = st.path/"selflearn"/run/"labels"/(sha+".npz")
    with np.load(path) as z:
        data = dict(z)
    proposals = json.loads(str(data["contact_events"]))
    proposals.append(dict(lo=8, hi=9, row=8, left=8, right=9, label=1,
                          reason="confirmed", priority=0.))
    data["contact_events"] = np.array(json.dumps(proposals))
    data["original"][8:] = data["state"][8:] = data["automatic_state"][8:] = 1
    np.savez(path, **data)
    with TestClient(W.create_app(st, "", no_auth=True, tap_only=True)) as c:
        cid = "e"*32
        sid = c.post("/api/start", json={"name":"Edges","client_id":cid}).json()["session"]["id"]
        base = dict(client_id=cid, session_id=sid, run=run, sha=sha)
        url = f"/api/plot/{sha}?run={run}"
        assert c.post("/api/claim", json=base).is_success
        assert c.get(url).json()["events"][0]["nearby"] == 8
        edit = dict(base, lo=1, hi=6, decision=-1, same_tap=True, row_index=4, request="edge")
        assert c.post("/api/review", json=dict(edit, decision=0)).status_code == 409
        gate = c.post("/api/review", json=edit).json()["gate"]
        assert gate["boundary_rows"] == 6 and gate["deferred"] == []
        plot = c.get(url).json()
        assert plot["state"] == [0,-1,-1,-1,-1,-1,-1,0,1,1]
        assert plot["events"][0]["reason"] == "edge" and not plot["pending"]
        _, stats = M.copy_labels(st, records, tmp_path/"labels", allow_unresolved=True)
        assert stats[0]["contact_answers"][0]["edge_anchor"] == 8
        veto = dict(base, lo=8, hi=9, row_index=8, decision=0, request="veto")
        assert c.post("/api/review", json=veto).json()["gate"]["deferred"] == [dict(sha=sha, row=4)]
        assert c.post("/api/undo", json=base).json()["gate"]["deferred"] == []
        assert c.post("/api/undo", json=base).json()["gate"]["review_regions"] == 2
        data["t"][8:] += 200
        np.savez(path, **data)
        assert c.get(url).json()["events"][0]["nearby"] is None


def test_confident_repeated_votes_cannot_widen_seed_or_approve_detached_contact():
    seed = [0, 1, 1, 0, 0, 0, 0, 0]
    y = [1, 1, 1, 1, 0, 0, 1, 1]
    score = [.99, .97, .99, .995, 0, 0, .999, .999]
    v = plan(y, score, seed=seed)
    assert v.state.tolist() == [-1, 1, 1, -1, 0, 0, -1, -1]
    assert np.flatnonzero(v.ignored).tolist() == [0, 3]
    assert len(v.pending) == 1 and v.pending[0]["reason"] == "missed"
    assert not v.promoted.any()
    again = plan(v.state, score, seed=seed)
    assert np.array_equal(again.state, v.state)


def test_old_run_is_narrowed_on_read_without_modifying_answers_or_snapshot(tmp_path, monkeypatch):
    import json
    st, run, records = fixture_state(tmp_path, monkeypatch)
    sha = records[1][1]["sha"]
    path = st.path/"selflearn"/run/"labels"/(sha+".npz")
    with np.load(path) as z:
        data = dict(z)
    data["original"][3:5] = 1
    data["contact_promoted"][2] = True
    data["automatic_state"][2:6] = 1
    data["automatic_state"][8:10] = 1
    events = [dict(lo=1, hi=6, row=5, left=2, right=5, label=1, reason="confirmed", priority=0.),
              dict(lo=8, hi=9, row=9, left=8, right=9, label=1, reason="confirmed", priority=0.)]
    data["contact_events"] = np.array(json.dumps(events))
    np.savez(path, **data)
    original = path.read_bytes()
    plot = W.plot_record(st, run, sha)
    assert plot["state"] == [0,-1,-1,1,1,-1,-1,0,-1,-1]
    assert plot["events"][0]["row"] == 4
    assert plot["pending"] == [9]
    assert M.review_state(st)["boundary_rows"] == 4
    out = tmp_path/"labels"
    M.copy_labels(st, records, out, allow_unresolved=True)
    assert np.load(out/"TAP"/"2.csv.npy").tolist() == plot["state"]
    assert path.read_bytes() == original
    meta = C.metadata(data)
    yes = dict(lo=1,hi=6,decision=1,positive=[[4,5]],contact_peak=5)
    no = dict(lo=8,hi=9,decision=0,positive=[],contact_peak=9)
    view = C.project(data["automatic_state"], [yes, no], meta)
    assert view.state.tolist() == [0,-1,-1,-1,1,1,-1,0,0,0]
    assert not view.pending
    assert C.project(data["automatic_state"], [], meta).state.tolist() == plot["state"]
