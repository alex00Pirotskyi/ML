"""Read-only analysis of the exact target builder and existing training reports.

Run from the repository root:
    python -m event_workstation.diagnose > tap_diagnosis.json

No training, model export, label edit, database migration or final-fold read.
"""
from __future__ import annotations
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
import sqlite3
import sys

import numpy as np
from . import student as S
from .engine import ROOT, LIGHT, POS, decision, read_df, data_path, TS

def read_meta(c,key,default=None):
    row=c.execute("SELECT v FROM meta WHERE k=?",(key,)).fetchone()
    return json.loads(row[0]) if row else default

def report_summary(path):
    def get(name,default):
        f=path/name
        return json.loads(f.read_text()) if f.is_file() else default
    report=get("report.json",{})
    trials=get("progress.json",[])
    rows=report.get("selected_models",[])
    if not rows and report.get("winner"):
        rows=[dict(report["winner"],rank=1)]
    if not rows:
        rows=[r for r in trials if "nominal" in r]
    def summarize(r):
        out={k:r.get(k) for k in ("rank","trial","model","bytes","size_bytes","passes_caps","target_shape","core_weight","params","data")}
        for mode in ("nominal","placement"):
            m=r.get(mode,{})
            out[mode]={k:m.get(k) for k in ("ref","recall","four_fraction","pair","double_both","unmatched_positive","latency_p50_ms")}
            out[mode]["by_kind"]={k:{z:v.get(z) for z in ("ref","recall","four_fraction","minutes","fp_min")} for k,v in m.get("by_kind",{}).items()}
        return out
    return dict(id=path.name,review_revision=report.get("review_revision"),
                fit_revision=report.get("fit_revision"),search=report.get("search"),
                status=report.get("status"),ranked=[summarize(r) for r in rows],
                trials=[summarize(r) for r in trials if "nominal" in r])

def count_trace(dest,trace):
    dest["accepted"]+=1
    dest["usable_by_current_rule"]+=int(trace["usable"])
    dest["no_core_rows"]+=int(trace["core_rows"]==0)
    dest["no_core_after_warmup"]+=int(trace["core_after_warmup"]==0)
    dest["four_observed_after_warmup"]+=int(trace["four_observed"])
    dest["core_rows_after_warmup"]+=trace["core_after_warmup"]
    dest["reason:"+trace["reason"]]+=1

def diagnose(state):
    db=state/"events.sqlite3"
    if not db.is_file():raise RuntimeError("Missing workstation database: "+str(db))
    # Use the SQLite read-only URI instead of State(), whose constructor
    # applies schema migrations. Snapshot only checked development records.
    with sqlite3.connect(db.resolve().as_uri()+"?mode=ro",uri=True,timeout=60) as c:
        c.row_factory=sqlite3.Row
        c.execute("PRAGMA query_only=ON")
        c.execute("BEGIN")
        revision=read_meta(c,"review_revision",0)
        fit_revision=read_meta(c,"fit_revision",0)
        latest=read_meta(c,"latest_student")
        active=read_meta(c,"active_student")
        records=[dict(r) for r in c.execute("SELECT * FROM rec WHERE fold IN (1,2,3) AND quality='checked' AND kind IN ('TAP','SWIPE') ORDER BY sha")]
        events=defaultdict(list)
        for row in c.execute(LIGHT+" AND r.fold IN (1,2,3) AND r.kind IN ('TAP','SWIPE') ORDER BY e.sha,e.at"):
            events[row["sha"]].append(dict(row))
    result={"scope":"Current checked development TAP/SWIPE labels only; no final fold access",
            "review_revision":revision,"fit_revision":fit_revision,
            "latest_student":latest,"active_student":active}
    root=state/"students"
    candidates=[root/id for id in dict.fromkeys([active,latest]) if isinstance(id,str) and "/" not in id and "\\" not in id and id not in (".","..") and (root/id).is_dir()]
    result["existing_runs"]=[report_summary(p) for p in candidates]
    grouped=defaultdict(Counter);provenance=defaultdict(Counter);roles=defaultdict(Counter)
    totals=Counter()
    for i,r in enumerate(records):
        df,_=read_df(data_path(r["path"]),r["sha"])
        signals=TS.signals(df);p=TS.prepare(signals);t=signals["t"]
        ev=events[r["sha"]];g=grouped[r["subtype"]]
        trace=[]
        y,w,n,omitted=S.make_targets(t,ev,r["kind"],signals,p,False,diagnostics=trace)
        assert n==sum(x["usable"] for x in trace) and n+omitted==len(trace)
        refs,_=S.recording_refs(df,r["kind"],Path(r["path"]).name)
        g["files"]+=1;g["repaired_reference_events"]+=len(refs)
        g["unresolved_candidates"]+=sum(decision(x)==-1 for x in ev)
        g["supervised_negative_candidates"]+=sum(decision(x)==0 for x in ev)
        valid=t>=1100
        g["rows_after_warmup"]+=int(np.count_nonzero(valid))
        g["positive_core_rows"]+=int(np.count_nonzero(valid&(y==1)))
        g["positive_shoulder_rows"]+=int(np.count_nonzero(valid&(y>0)&(y<1)))
        g["negative_rows"]+=int(np.count_nonzero(valid&(y==0)))
        g["unknown_rows"]+=int(np.count_nonzero(valid&(y<0)))
        for x in trace:
            for dest in (totals,g,provenance[x["provenance"]],roles[x["role"]]):
                count_trace(dest,x)
        if i%100==0:print("DIAGNOSTIC",i,len(records),file=sys.stderr,flush=True)
    result.update(target_totals=dict(totals),by_gesture={k:dict(v) for k,v in sorted(grouped.items())},
                  by_provenance={k:dict(v) for k,v in sorted(provenance.items())},
                  by_event_role={k:dict(v) for k,v in sorted(roles.items())},
                  notes=["Repaired references are proxy events, not independent physical ground truth.",
                         "An untrainable event can retain partial positive rows; no_core_rows distinguishes this.",
                         "The current target builder and earlier run may differ in revision. Compare the revisions.",
                         "Four observed samples require actual logged spacing; this is not proof of four firmware runs.",
                         "The diagnostic uses the tight target variant, before sampling and augmentation."])
    return result

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--state",type=Path,default=ROOT/"event_workstation"/"state")
    a=p.parse_args()
    print(json.dumps(diagnose(a.state),indent=2,allow_nan=False))
if __name__=="__main__":main()
