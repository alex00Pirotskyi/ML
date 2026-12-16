"""Executable invariants for the continuous TAP workstation."""
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from event_workstation import continuous_tap as CT, engine as E, regression_features as RF
from event_workstation import simple_web, student, tap_evidence, tap_inventory, tap_queue
from event_workstation import tap_score_v2 as V
from event_workstation.jobs import Jobs


def arrays():
    t = 1000. + np.arange(160) * 5.
    seed = np.zeros(len(t), np.float32)
    ids = np.zeros(len(t), np.int64)
    for i, k in enumerate([10, 35, 44], 1):
        ix = np.arange(k-3, k+4)
        ids[ix] = i
        seed[ix] = np.exp(-.5*((ix-k)/2.)**2)
    score = np.zeros_like(seed)
    score[[35, 44, 68, 71, 77]] = [.95, .24, .92, .66, .91]
    context = score.copy()
    context[[44, 115]] = [.97, .9]
    evidence = np.zeros(len(t), np.uint8)
    evidence[99] = 2
    return dict(t=t, baseline=seed, tap_id=ids, score=score, context=context,
                evidence=evidence, timestamp=t.astype(np.int64),
                acc=np.zeros((3, len(t))), emg=np.zeros((3, len(t))))


def row(kind="TAP", fold=1, digit="a"):
    return dict(kind=kind, fold=fold, sha=digit*64, path=f"DATA_TAP/{kind}/{digit}.csv",
                subtype="double" if kind=="TAP" else kind.lower(), rows=160)


def test_bootstrap_only_reads_dev_and_can_resume(tmp_path, monkeypatch):
    data = tmp_path / "DATA"
    data.mkdir()
    files = []
    for f, kind in enumerate(["TAP", "TAP", "SWIPE", "FINGER", "TAP"]):
        dest = dict(dataset="DATA_TAP", category=kind, class_id=1,
                    relative_csv_path=f"DATA_TAP/{kind}/r{f}.csv")
        files.append(dict(file_id=f"f{f}", fold_id=f, destinations=[dest],
                          organized_content_sha256=str(f)*64))
    roadmap = data / "fold_roadmap_files.json"
    roadmap.write_text(json.dumps(dict(n_folds=5, default_fold_plan=E.FILE_PLAN, files=files)))
    monkeypatch.setattr(E, "ROOT", tmp_path)
    opened = []
    monkeypatch.setattr(E, "read_df", lambda p, sha: (opened.append(sha[0]), sha))
    monkeypatch.setattr(E, "ContactModel", lambda: object())
    monkeypatch.setattr(E, "contact_quality", lambda *a: "checked")
    state = E.State(tmp_path / "test")
    for _ in range(2):
        records = tap_inventory.records(state, tmp_path / "p.json")
        assert {r["fold"] for r in records} == {1, 2, 3, 4}
        assert next(r for r in records if r["fold"] == 4)["quality"] == "deferred"
    assert sorted(opened) == ["1", "2", "3"]
    assert not state.get("scan_complete")
    assert state.get(tap_inventory.INVENTORY_KEY)["reserved"] == 1
    roadmap.write_text(roadmap.read_text()+" ")
    with pytest.raises(RuntimeError, match="roadmap changed"):
        tap_inventory.records(state, tmp_path / "p.json")


def test_pointer_can_propose_only_a_measured_impact_and_does_not_create_a_target():
    t = 1200 + np.arange(160)*5.
    acc = np.zeros((len(t), 3))
    acc[[30, 70, 120], 0] = [1., .25, .9]
    ids = np.zeros(len(t), int)
    ids[30] = 1
    pointer = np.zeros(len(t), int)
    pointer[68:74] = 1
    pointer[145:149] = 1
    proposed = tap_evidence.proposals(t, ids, acc, pointer, np.ones(len(t)))
    assert np.flatnonzero(proposed).tolist() == [70, 120]
    assert proposed[70] == 2 and proposed[120] == 1
    y, w, _, _ = CT.build(t, ids.astype(float), ids, [], "SWIPE", evidence=proposed)
    assert y[30] == 1 and y[70] == y[120] == -1
    assert w[70] == w[120] == 0 and y[145] == 0


def test_unseeded_file_is_not_all_negative_and_human_overrides_survive():
    a = arrays()
    empty = np.zeros(len(a["t"]))
    human = [dict(seq=i, lo=k, hi=k, decision=d) for i, (k, d) in
             enumerate([(55, 1), (99, 0), (115, -1)])]
    y, w, _, stats = CT.build(a["t"], empty, empty, human, "TAP", a["score"],
                              evidence=a["evidence"], context=a["context"])
    assert stats["unseeded_recordings"] == 1
    assert y[55] == 1 and 0 < y[54] < 1
    assert y[99] == 0 and w[99] == 3
    assert (y[110:122] == -1).all() and np.all(w[y < 0] == 0)
    assert y[130] == -1


def test_disagreement_and_double_taps_keep_unique_event_ids(tmp_path):
    data = arrays()
    tasks = tap_queue.candidates(row(), data)
    reasons = {x["peak"]: x["reason"] for x in tasks}
    assert 10 not in reasons and 71 not in reasons
    assert reasons[35] == "agreement" and reasons[44] == "split"
    assert reasons[68] == reasons[77] == reasons[115] == "miss"
    assert reasons[99] == "press"
    for r in (row(fold=4), row(fold=0), row(kind="FINGER")):
        with pytest.raises(ValueError):
            tap_queue.candidates(r, data)
    tasks += tap_queue.candidates(row("SWIPE", 2, "b"), data)
    tap_queue.publish(tmp_path, tasks)
    q = tap_queue.pending(tmp_path, [])
    assert {x["kind"] for x in q["items"][:2]} == E.POS
    assert all(not x["audit"] for x in q["items"])
    assert tap_queue.pending(tmp_path, [], offset=1)["items"] == q["items"][1:]
    review = dict(sha="a"*64, lo=68, hi=68)
    after = tap_queue.pending(tmp_path, [review])
    assert after["remaining"] == q["remaining"]-1
    assert any(x["sha"] == "a"*64 and x["peak"] == 77 for x in after["items"])
    assert tap_queue.pending(tmp_path, []) == q
    audits = tap_queue.pending(tmp_path, [], "audit")
    assert {x["reason"] for x in audits["items"]} == {"agreement", "background"}


def test_aligned_profile_is_bounded_and_respects_human_centers():
    a = arrays()
    t, seed, ids, x, z = [a[k] for k in ("t","baseline","tap_id","score","context")]
    x[35] = z[35] = .1
    x[37] = z[37] = .94
    assert CT.aligned_peak(t, seed, x, z, 32, 39) == 37
    assert CT.aligned_peak(t, seed, x, z*.2, 32, 39) == 35
    gap = t.copy()
    gap[36:] += 45
    assert CT.aligned_peak(gap, seed, x, z, 32, 39) == 35
    reviews = [dict(seq=1, lo=35, hi=35, decision=1),
               dict(seq=2, lo=44, hi=44, decision=0)]
    y, w, trace, _ = CT.build(t, seed, ids, reviews, "SWIPE", x, flat=True,
                              align=True, context=z, evidence=a["evidence"])
    assert y[35] == 1 and w[35] == 3 and trace[0]["peak"] == 35
    assert np.all(y[41:48] == 0)
    assert np.count_nonzero(y > 0) <= 9
    assert y[115] == -1 and w[115] == 0


def test_rfe_keeps_explicit_no_and_yes_under_tiny_quota():
    y = np.tile([0., .3, .9, 1., 0.], 60)
    folds = np.repeat([1, 2, 3], 100)
    reviewed = np.zeros(len(y), bool)
    reviewed[[0, 3, 100, 103, 200, 203]] = True
    ix = RF.sample_indices(y, folds, np.zeros_like(reviewed), max_rows=6, reviewed=reviewed)
    assert set(np.flatnonzero(reviewed)) <= set(ix)
    with pytest.raises(ValueError):
        RF.sample_indices(y, folds, np.zeros_like(reviewed), reviewed=reviewed[:-1])


def test_isolated_server_auth_save_trace_undo_and_rescore(tmp_path, monkeypatch):
    st = E.State(tmp_path)
    sid = V.create_session(st, "fresh")["id"]
    other = V.create_session(st, "different")["id"]
    run = "20261216-080000-1234567890ab"
    folder = V.root(st) / "runs" / run
    (folder / "scores").mkdir(parents=True)
    rows = [row(), row("SWIPE", 2, "b"), row("FINGER", 3, "c")]
    tasks = []
    for record in rows[:2]:
        np.savez(folder / "scores" / (record["sha"]+".npz"), **arrays())
        tasks += tap_queue.candidates(record, arrays())
    summary = tap_queue.publish(folder, tasks)
    E.atomic_json(folder / "manifest.json", dict(run=run, policy=V.POLICY, recordings=rows,
                  queue=summary, session_id=sid, score_target_policy=CT.POLICY, review_revision=0))
    E.atomic_json(V.root(st) / "latest.json", dict(run=run, session_id=sid))
    launched = []
    monkeypatch.setattr(Jobs, "start", lambda self, name, options: launched.append((name,options)) or {})
    prefix = "/api/tap-score-v2/"
    with TestClient(simple_web.create_app(st, "token", tap_only=True)) as c:
        assert "TAP regression" in c.get("/").text
        assert c.get("/fit-check").status_code == c.get("/muscle-activity").status_code == 404
        assert c.get(prefix+"queue", params=dict(run=run, session_id=sid)).status_code == 401
        c.headers.update({"Authorization": "Bearer token"})
        assert c.get(prefix+"queue", params=dict(run=run, session_id=other)).status_code == 409
        assert c.get(prefix+"queue", params=dict(run=run, session_id=sid)).is_success

        def review(k, d, key, session=sid, sha="a"*64, mode="guided"):
            return c.post(prefix+"review", json=dict(session_id=session,run=run,sha=sha,
                          lo=k,hi=k,decision=d,mode=mode,request="test-request-"+key))
        assert review(10,1,"warmup").status_code == 409
        assert review(35,1,"wrong",session=other).status_code == 409
        assert review(35,1,"first",mode="audit").is_success
        assert review(35,1,"first",mode="audit").is_success
        assert review(36,0,"same_identity").status_code == 409
        assert review(44,0,"second").is_success
        assert review(68,1,"third",sha="b"*64).is_success
        info = V.review_diagnostics(st,sid,True)
        assert info["revision"] == 3 and info["scores_stale"]
        assert info["impact"] == dict(off_seed_taps=1,vetoed_seeds=1,blind_checks=1)
        assert V.review_evidence(st,sid)[1]["context"] == pytest.approx(.95)
        assert c.post(prefix+"train",json=dict(session_id=sid)).status_code == 409
        assert c.post(prefix+"train",json=dict(session_id=sid,refresh_scores=True)).is_success
        assert launched == [("regression",dict(tap_score_v2_session=sid,trials=60,refresh_scores=True))]
        assert c.post(prefix+"undo",json=dict(session_id=sid,revision=2)).status_code == 409
        assert c.post(prefix+"undo",json=dict(session_id=sid,revision=3)).is_success
        assert V.review_diagnostics(st,sid,True)["impact"]["off_seed_taps"] == 0
        assert not V._all_reviews(st,other)
        assert review(68,-1,"uncertain").is_success
        query=dict(session_id=sid,run=run,mode="recheck")
        pending=c.get(prefix+"queue",params=query).json()["items"]
        assert len(pending)==1 and pending[0]["peak"]==68
        body=dict(session_id=sid,run=run,sha="a"*64,lo=68,hi=68,decision=1,
                  request="review-resolution",mode="recheck",resolves=pending[0]["resolves"])
        assert c.post(prefix+"review",json={**body,"sha":"b"*64}).status_code==409
        assert c.post(prefix+"review",json=body).is_success
        assert not c.get(prefix+"queue",params=query).json()["items"]
        assert c.post(prefix+"review",json={**body,"request":"duplicate-resolution"}).status_code==409
        assert c.post(prefix+"undo",json=dict(session_id=sid)).is_success
        assert c.get(prefix+"queue",params=query).json()["items"]==pending
        assert V._all_reviews(st,sid)[-1]["decision"]==-1


def test_event_precision_counts_extra_clicks_on_both_sources(monkeypatch):
    class Model:
        def predict(self, x):
            return np.zeros(len(x))
    t = 1200 + np.arange(200)*4.
    records = [dict(kind=k, subtype=s, t=t, X=t[:,None], refs=[1300.], like=[])
               for k,s in [("TAP","normal"),("FINGER","finger")]]
    outputs = iter([np.array([1300.,1750.]), np.array([1600.])])
    monkeypatch.setattr(student,"replay",lambda *args:next(outputs))
    m = student.metrics(Model(), records, "nominal")
    assert m["recall"] == 1 and m["event_precision_proxy"] == pytest.approx(1/3)
    assert m["negative_clicks"] == 1 and m["event_f1_proxy"] == .5


def test_selection_prefers_protection_and_does_not_reward_silence():
    caps = dict(finger=1., fist=1., hand=1., other=1.)

    def measured(matched, fp, exposure=.7):
        by_kind = {kind:dict(minutes=1.,total_minutes=1./exposure, observed_fraction=exposure,
                              fp_min=fp if kind=="finger" else 0.) for kind in ("finger","fist","hand")}
        return dict(matched=matched, ref=100, negative_clicks=fp, unmatched_positive=0,
                    by_kind=by_kind,recall=matched/100.,four_fraction=.4,double_both=.65)

    def rank(m):
        return student.rank(m,m,caps,9200)

    useful = measured(73,2)
    assert not rank(useful)[0]
    assert rank(useful) > rank(measured(0,0))
    assert rank(useful) > rank(measured(80,12))
    assert rank(measured(66,0,1.)) > rank(useful)
