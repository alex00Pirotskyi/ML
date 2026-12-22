#ifndef LP_ACTIVITY_V8_DETECTION_H
#define LP_ACTIVITY_V8_DETECTION_H
/* Experimental local recruitment score, not force or calibrated probability.
 * Use before PSD mean subtraction. Reset on refit, reconnect or gap >60 ms.
 * Predictions and reset must be called in the same translation unit. */
#define LP_ACTIVITY_RUNTIME_VERSION 8
#define LP_ACTIVITY_LOCAL_DETECTION 1
#define LP_ACTIVITY_V8_THRESHOLD_PERCENT 88
#include "core_type_def.h"
#if NUM_EMG_ZONES != 5
#error "Five raw PSD zones required"
#endif
#include <stdint.h>
static inline float lp_psd_db(uint16_t code)
{
    /* 10*log10(10^(code/10000)-1+0.001), interpolated to <0.10 dB.
     * Denser knots in the low-power region preserve weak changes. */
    static const uint16_t x[] = {
        0, 1, 2, 3, 4, 6,
        8, 12, 16, 24, 32, 48,
        64, 96, 128, 192, 256, 384,
        512, 768, 1024, 1536, 2048, 3072,
        4096, 6144, 8192, 12288, 16384, 24576,
        32768, 49152, 65535,
    };
    static const float y[] = {
        -30.000000f, -29.099943f, -28.354618f, -27.718528f, -27.163690f, -26.229660f,
        -25.461062f, -24.240133f, -23.287410f, -21.843225f, -20.759542f, -19.167228f,
        -18.000896f, -16.316957f, -15.098768f, -13.353445f, -12.095871f, -10.294390f,
        -8.992057f, -7.112180f, -5.736486f, -3.713096f, -2.193175f, 0.126756f,
        1.956311f, 4.936373f, 7.478603f, 12.023950f, 16.283078f, 24.560847f,
        32.765706f, 49.151947f, 65.534999f,
    };
    unsigned lo = 0, hi = sizeof(x)/sizeof(x[0]) - 1;
    while (hi - lo > 1) {
        unsigned m = (hi + lo) / 2;
        if (code < x[m]) hi = m;
        else lo = m;
    }
    return y[lo] + (y[hi] - y[lo]) * ((float)(code - x[lo]) / (x[hi] - x[lo]));
}


/* Electrode-local, causal PSD encoder. The first 46 fresh frames establish
 * a robust baseline. Caller resets the stream on a gap or a refit. */
#define MA_WARM 46
#define MA_INPUTS 32
typedef struct {
    float startup[4][MA_WARM], center[4], scale[4];
    float prev, quick, slow;
    unsigned warm, blocked;
#ifdef MA_LEGACY_FEATURES
    lp_psd_channel_t legacy;
#endif
} ma_local;

static inline float ma_abs(float v) { return v < 0.f ? -v : v; }
static inline float ma_median(float *a) {
    for (int i=1; i<MA_WARM; ++i) {
        float x=a[i];
        int j=i;
        while (j>0 && a[j-1]>x) {a[j]=a[j-1]; --j;}
        a[j]=x;
    }
    return .5f*(a[22]+a[23]);
}
static inline int ma_frame(ma_local *s, const uint16_t raw[5], float f[MA_INPUTS]) {
    float b[4];
    int bad=raw[0]==65535;
    for (unsigned i=0;i<4;++i) {
        bad |= raw[i+1]==65535;
        b[i]=lp_psd_db(raw[i+1]);
    }
    float db=((b[0]+b[3])+2.f*(b[1]+b[2]))/6.f;
    if (bad || db < -23.f) {
        s->warm=0; s->blocked=0;
#ifdef MA_LEGACY_FEATURES
        s->legacy.count=0;
        for (unsigned i=0;i<LP_PSD_BINS;++i) s->legacy.hist[i]=0;
#endif
        return 0;
    }
#ifdef MA_LEGACY_FEATURES
    lp_psd_update(&s->legacy,raw,f,0);
#endif
    if (s->warm<MA_WARM) {
        for (unsigned i=0;i<4;++i) s->startup[i][s->warm]=b[i];
        if (++s->warm == MA_WARM) {
            for (unsigned i=0;i<4;++i) {
                float *a=s->startup[i];
                s->center[i]=ma_median(a);
                for (unsigned j=0;j<MA_WARM;++j) a[j]=ma_abs(a[j]-s->center[i]);
                float sd=1.4826f*ma_median(a);
                s->scale[i]=sd<.8f?.8f:sd;
            }
            s->prev=s->quick=s->slow=0.f;
        }
        return 0;
    }
    float lo=100.f, hi=-100.f, sum=0.f, rise=0.f;
    for (unsigned i=0;i<4;++i) {
        float delta=b[i]-s->center[i];
        float z=delta/s->scale[i];
        if (z<lo) lo=z;
        if (z>hi) hi=z;
        sum+=z;
        rise+=delta;
        f[16+i]=z;
    }
    sum*=.25f; rise*=.25f;
    s->quick+=.55f*(sum-s->quick);
    s->slow+=.10f*(sum-s->slow);
    f[20]=sum; f[21]=lo; f[22]=hi-lo;
    f[23]=rise; f[24]=(b[2]+b[3]-b[1]-b[0])*.5f;
    f[25]=lp_psd_db(raw[0])-db;
    f[26]=sum-s->prev; f[27]=s->quick; f[28]=s->slow;
    f[29]=s->quick-s->slow; f[30]=s->prev; f[31]=db;
    s->prev=sum;
    /* Do not learn an ongoing response as rest. Bound the influence of
     * one noisy band even during a quiet frame. */
    if (sum<.65f && sum> -2.f && s->quick<.65f && s->slow<.65f) {
        for (unsigned i=0;i<4;++i) {
            float z=f[16+i];
            if (z>2.f) z=2.f;
            if (z< -2.f) z=-2.f;
            s->center[i]+=.003f*z*s->scale[i];
        }
    }
    /* Optional artifact ablation. This flag does not mask evaluation. */
    if (db>10.f && (f[25]>1.f || f[24]>7.f)) s->blocked=6;
    else if (s->blocked) --s->blocked;
    return s->blocked?2:1;
}

typedef struct {
    ma_local channel[3];
    uint16_t previous[3][5];
    float cache[3];
    uint8_t initialized, valid;
} lp_activity_v8_state;

static inline float ma_score(const float *f) {
    float m=-0x1.868be00000000p-2f;
    m += f[16] * 0x1.5617020000000p-2f;
    m += f[17] * 0x1.05d9600000000p-1f;
    m += f[18] * 0x1.4371220000000p-2f;
    m += f[19] * -0x1.cb9a880000000p-3f;
    m += f[20] * 0x1.dfb6d20000000p-3f;
    m += f[21] * -0x1.1793280000000p-2f;
    m += f[22] * -0x1.4b5d0c0000000p-3f;
    m += f[23] * 0x1.0bd3a40000000p-2f;

    return .5f+.5f*m/(2.f+ma_abs(m));
}
static inline void lp_activity_v8_clear(lp_activity_v8_state *s) {
    volatile uint8_t *p=(volatile uint8_t*)s;
    for(unsigned i=0;i<sizeof(*s);++i)p[i]=0;
}
/* Set counted=1 only when a hardware counter confirms a fresh spectrum,
 * even if every power code is identical. Returns the three validity bits. */
static inline uint8_t lp_activity_v8_update(lp_activity_v8_state *s,const t_core *core,
                                              int counted,float out[3]){
    int fresh=counted || !s->initialized;
    for(unsigned c=0;c<3;++c) for(unsigned b=0;b<5;++b){
        uint16_t v=core->emg_psd[0][c][b];
        fresh |= v!=s->previous[c][b]; s->previous[c][b]=v;
    }
    if(fresh) {
        s->initialized=1; s->valid=0;
        for(unsigned c=0;c<3;++c) {
            float f[MA_INPUTS];
            const int valid=ma_frame(&s->channel[c],s->previous[c],f);
            if (valid) {
                s->valid|=(uint8_t)(1u<<c);
                float value=ma_score(f);
                s->cache[c]=value;
            } else s->cache[c]=0.f;
        }
    }
    for(unsigned c=0;c<3;++c)out[c]=s->cache[c];
    return s->valid;
}
static lp_activity_v8_state ma_default;
static inline void lp_activity_v8_reset(void){lp_activity_v8_clear(&ma_default);}
static inline uint8_t lp_activity_v8_predict(const t_core *core,float scores[3]){
    return lp_activity_v8_update(&ma_default,core,0,scores);
}
#endif
