"""LP field evaluation has no dependency on a user's private test data."""
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd
import pytest

from event_workstation.lp_bench import capture, events, paired, settling


def test_timing_counts_include_failures_and_do_not_impute_missing_releases():
    assert events.tap_start([20,5,17,17]) == 3
    assert events.tap_start([17,0,20]) is None
    table = []
    for delta, started in [(None,False),(None,True),(-301,True),(-300,True),(400,True),(401,True)]:
        state = events.outcomes(delta, started)
        table.append(dict(group="one", outcome=state, delay_ms=delta, support=1.,
                          after_150_250=0., after_400_750=0.))
    line = events.summary(pd.DataFrame(table), ["group"]).iloc[0]
    assert (line.starts,line.missed,line.early,line.unreleased,line.over400,line.in_window)==(5,1,1,1,1,2)
    assert line.median_ms == 400 and line.p90_ms == pytest.approx(400.8)


def test_reject_wrong_handler_and_model_before_compiling(tmp_path):
    wrong = tmp_path / "fake.h"
    wrong.write_text("wrong")
    with pytest.raises(ValueError, match="original"):
        events.compile_handler(wrong)
    with pytest.raises(ValueError, match="reference"):
        paired.models(tmp_path, wrong)


def test_replay_is_causal_and_truncates_percentages():
    def fake(n, x, dest):
        dest.fill(.259)
    assert np.all(paired.predict(fake, np.zeros((10,3,5))) == 25)
    t = np.arange(0,5000,20.)
    data = np.zeros((len(t),3),np.int8)
    data[t>=1520] = 100
    def handler(rows, start):
        assert rows[start,0] == 0 and rows[start+2,0] == 100
        return -1, np.zeros(rows.shape, np.uint8)
    item, = paired.proxy(handler, data, t, t, [(1510,3000)])
    assert item["outcome"] == "unreleased"


def test_c_capture_roundtrip_and_missing_record_rejection(tmp_path):
    (tmp_path / "test.c").write_text('''
#include <stdio.h>
#define LP_BENCH_SINK(p,n) fwrite(p,n,1,stdout)
#define LP_BENCH_MODEL_SHA "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
#define LP_BENCH_FW_SHA "0123456789abcdef0123456789abcdef01234567"
#include "lp_bench_capture.h"
int main(void) {
    lp_bench_state s;
    lp_bench_begin(&s);
    lp_bench_contact(&s,0,0);
    lp_bench_adc(&s,1,-8000000,7,1234);
    int16_t imu[6]={1,2,3,-4,-5,-6};
    lp_bench_imu(&s,2,imu);
    uint16_t v[15]={180,230};
    float scores[3]={.705f,.71f,.05f};
    uint32_t first=lp_bench_spectrum(&s,3,v);
    uint32_t p=lp_bench_predicted(&s,4,first,scores);
    lp_bench_update(&s,10,p,70,71,5,0,0,0,0);
    lp_bench_contact(&s,20,1);
    lp_bench_update(&s,30,p,70,71,5,20,1,1,0);
    lp_bench_contact(&s,50,0);
    const float low[3]={0,0,0};
    p=lp_bench_predicted(&s,51,first,low);
    lp_bench_update(&s,60,p,0,0,0,0,0,1,0);
    lp_bench_update(&s,80,p,0,0,0,0,0,0,5);
    lp_bench_end(&s,100);
    return 0;
}
''')
    exe = tmp_path / "capture"
    subprocess.run(["cc","-Wall","-Werror","-std=c99","-I",str(Path(capture.__file__).parent),
                    str(tmp_path/"test.c"),"-o",str(exe)],check=True)
    raw = subprocess.check_output([str(exe)])
    tables, meta = capture.decode(raw)
    assert tables["A"].adc1[0] == -8000000 and tables["I"].gz[0] == -6
    assert tables["S"].ch1_z1[0] == 230
    def no_release(rows, start):
        return -1, np.zeros(rows.shape, np.uint8)
    report, _ = capture.analyze(tables, meta, {}, no_release)
    assert report["starts"] == report["repeated_predictions"] == 1
    assert report["mismatched_ticks"] == 0
    assert report["button_up_ms"] == pytest.approx(.030)
    assert report["score_to_up_ms"] == pytest.approx(.020)
    tables["C"].loc[1,"a"] = 2
    report, _ = capture.analyze(tables, meta, {}, no_release)
    assert report["contact"] == "ambiguous" and "button_up_ms" not in report
    for broken in [raw[:-1],raw[120:],raw[:120]+raw[132:]]:
        with pytest.raises(ValueError):
            capture.decode(broken)


def test_probe_preserves_quantized_scores(tmp_path):
    folder = tmp_path/"normal"
    folder.mkdir()
    regular = paired.activity_replay.compile_replay(paired.REFERENCE, folder)
    instrumented = settling.probe(paired.REFERENCE, tmp_path)
    t, raw = settling.ramp(12,400,5)
    assert len(t) == len(raw)
    result = np.empty((len(raw),3,3),np.float32)
    instrumented(len(raw),raw,result)
    np.testing.assert_array_equal((result[:,0]*100).astype(np.int8), paired.predict(regular,raw))


def test_plan_preserves_complete_three_way_blocks_and_separate_controls():
    from event_workstation.lp_bench.plan import schedule
    rows = list(schedule(12))
    assert rows == list(schedule(12)) and rows != list(schedule(13))
    plan = pd.DataFrame(rows)
    matched = plan[plan.motion != "still"]
    assert len(matched) == 54
    for _, trial in matched.groupby("block"):
        assert len(trial) == 3 and trial.condition.nunique() == 3
        assert trial.orientation.nunique() == trial.matched_effort.nunique() == trial.motion.nunique() == 1
