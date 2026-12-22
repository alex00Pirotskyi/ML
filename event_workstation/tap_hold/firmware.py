"""Standalone experimental TAP_HOLD.h. One state per stream and no button-down path."""

from hashlib import sha256
import ctypes
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import numpy as np

from ..activity_v8.export import size, literal
from ..activity_export import _compile
from .training import features

SOURCE = """
#ifndef MUDRA_TAP_HOLD_H
#define MUDRA_TAP_HOLD_H
/* Experimental. Input is the original 3 x 5 unsigned log PSD, before centering.
 * Call on every fresh spectrum including idle, using monotonic milliseconds.
 * Only call tap_hold_begin on an external confirmed TAP. Zero means unready.
 * Send button-up on return 1. Abort if the sensor stops or contact is lost.
 * The score is conditional support, not local muscle intensity. */
#include <stdint.h>
#define TAP_HOLD_VERSION 1
#define TAP_HOLD_THRESHOLD %d
#define TAP_HOLD_VOTES %d
%s
static inline uint8_t th_score(const float *f) {
    static const float weights[]={%s};
    static const uint8_t feature[]={%s}, jump[]={%s};
    float sum=0.f;
    for(unsigned k=0;k<sizeof(feature);){
        unsigned i=k;
        while(feature[i]<254) i+=f[feature[i]]<=weights[i]?1u:jump[i];
        sum+=weights[i];
        while(feature[k]!=254) ++k;
        ++k;
    }
    return (uint8_t)(100.f*(.5f+.5f*sum/(2.f+th_abs(sum))));
}
static inline int tap_hold_update(tap_hold_state *s,const uint16_t psd[3][5],uint32_t ms,uint8_t *score) {
    if(score)*score=0;
    if(s->seen && ms==s->last)return 0;
    int expired=tap_hold_expired(s,ms);
    if(s->seen && ms-s->last>60u)s->low=0;
    if(expired)tap_hold_reset(s);
    unsigned usable=0;
    for(unsigned c=0;c<3;c++){
        unsigned hi=0;
        for(unsigned b=1;b<5;b++) if(psd[c][b]>hi)hi=psd[c][b];
        usable+=hi>=15u && hi<65535u && psd[c][0]<65535u;
    }
    if(!usable){
        int up=s->tracking||expired;
        tap_hold_reset(s);
        return up;
    }
    float f[TH_DIM];
    th_features(s,psd,ms,f);
    if(!s->tracking)return expired;
    uint8_t q=th_score(f);
    if(score)*score=q;
    if(q<TAP_HOLD_THRESHOLD){if(s->low<255u)s->low++;}
    else if(s->low)s->low--;
    if(ms-s->down>=90u && s->low>=TAP_HOLD_VOTES){
        tap_hold_cancel(s);
        return 1;
    }
    return 0;
}
#endif
"""


def header(nodes, threshold, count):
    weights, feature, jump = zip(*nodes)
    return SOURCE.lstrip() % (
        threshold,
        count,
        features(),
        ",\n".join(literal(v) for v in weights),
        ",".join(map(str, feature)),
        ",".join(map(str, jump)),
    )


PROBE = """
#include "TAP_HOLD.h"
static tap_hold_state state;
int update(const uint16_t psd[3][5],uint32_t ms,uint8_t *q,int action){
    if(action==1) return tap_hold_begin(&state,ms);
    if(action==2) tap_hold_reset(&state);
    if(action==3) tap_hold_cancel(&state);
    return tap_hold_update(&state,psd,ms,q);
}
"""
HOST = """
#include "TAP_HOLD.h"
int run(int n,int begin,uint32_t down,const uint32_t *time,const uint16_t *x,uint8_t *q){
    tap_hold_state s;
    tap_hold_reset(&s);
    int release=-1;
    for(int i=0;i<n;i++){
        if(i==begin && !tap_hold_begin(&s,down))return -2;
        int up=tap_hold_update(&s,(const uint16_t (*)[5])(x+15*i),time[i],q+i);
        if(up) {
            if(i<begin || release>=0) return -3;
            release=i;
        }
    }
    return release;
}
"""


def compile_header(path, build):
    (build / "TAP_HOLD.h").write_bytes(path.read_bytes())
    (build / "run.c").write_text(HOST)
    _compile(build, ["-fPIC", "-shared", "run.c", "-o", "run.so"])
    f = ctypes.CDLL(str(build / "run.so")).run
    ptr = lambda typ: np.ctypeslib.ndpointer(typ, flags="C_CONTIGUOUS")
    f.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_uint32, ptr("u4"), ptr("u2"), ptr("u1")]
    f.restype = ctypes.c_int
    return f


def verify(path, tr, raw, q, delays):
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        run = compile_header(path, folder)
        t = tr.time.astype("u4")
        checked = 0
        total = 0
        start = time.perf_counter()
        for i, (j, b, e, d) in enumerate(zip(tr.record, tr.first, tr.stop, tr.down)):
            values = np.empty(e - j, "u1")
            pos = run(len(values), b - j, int(d), t[j:e], raw[j:e], values)
            if pos < -1:
                raise ValueError(f"Trial {i} unarmed or multiple releases ({pos})")
            up = np.nan if pos < 0 else t[pos + j] - tr.up[i]
            if not ((np.isnan(up) and np.isnan(delays[i])) or up == delays[i]):
                raise ValueError(f"Release mismatch on trial {i} at {up} vs {delays[i]}")
            end = e if pos < 0 else j + pos + 1
            if not np.array_equal(values[b - j : end - j], q[b:end]):
                raise ValueError(f"Streaming score mismatch on trial {i}")
            checked += end - b
            total += len(values)
        return dict(
            sha256=sha256(path.read_bytes()).hexdigest(),
            trials=tr.n,
            active_frames=int(checked),
            integer_mismatches=0,
            first_release_mismatches=0,
            host_replay_us_per_frame=1e6 * (time.perf_counter() - start) / total,
            hardware=size(folder, PROBE),
        )
