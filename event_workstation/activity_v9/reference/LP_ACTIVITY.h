#ifndef LP_ACTIVITY_V9_H
#define LP_ACTIVITY_V9_H
/* local-psd-v9.1 / local-normalized-v9.1 / quiet-excursions-v9.1
 * Experimental local activation evidence. Uncalibrated. Raw PSD before centering.
 * Reset in the same translation unit on startup, refit, reconnect or gap >150 ms.
 * Warmup and invalid spectra return zero. Use validity bits to distinguish these.
 * Compile with -ffp-contract=off and without fast-math for reproducible scores. */
#define LP_ACTIVITY_RUNTIME_VERSION 9
#define LP_ACTIVITY_NUM_OUTPUTS 3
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

/* Every persistent field belongs to a single electrode. */
#define MA9_WARM 32
#define MA9_DIM 32
typedef struct {
    float init[4][MA9_WARM], center[4], scale[4], fast, slow, last;
    uint8_t used;
#ifdef MA9_COMPARISON
    lp_psd_channel_t prior;
#endif
} ma9_local;

static inline float ma9_abs(float x){return x<0.f?-x:x;}
static inline float ma9_limit(float x,float low,float high){
    return x<low?low:(x>high?high:x);
}
static inline float ma9_median(float *v){
    for(int i=1;i<MA9_WARM;i++){
        int j=i;
        float z=v[j];
        while(j && v[j-1]>z){ v[j]=v[j-1];--j; }
        v[j]=z;
    }
    return .5f*(v[15]+v[16]);
}
static inline int ma9_encode(ma9_local *s,const uint16_t *raw,float *f){
    float x[4];
    int clipped=raw[0]==65535;
    for(unsigned i=0;i<4;i++){
        x[i]=lp_psd_db(raw[i+1]);
        clipped|=raw[i+1]==65535;
    }
    float db=((x[0]+x[3])+2.f*(x[1]+x[2]))/6.f;
    if(clipped || db<=-23.f){
        s->used=0;
#ifdef MA9_COMPARISON
        s->prior.count=0;
        for(unsigned j=0;j<LP_PSD_BINS;j++)s->prior.hist[j]=0;
#endif
        return 0;
    }
#ifdef MA9_COMPARISON
    lp_psd_update(&s->prior,raw,f,0);
#endif
    if(s->used<MA9_WARM){
        for(unsigned b=0;b<4;b++)s->init[b][s->used]=x[b];
        if(++s->used==MA9_WARM){
            for(unsigned b=0;b<4;b++){
                float *v=s->init[b];
                float median=ma9_median(v);
                s->center[b]=.5f*(v[9]+v[10]);
                for(unsigned j=0;j<MA9_WARM;j++)v[j]=ma9_abs(v[j]-median);
                s->scale[b]=ma9_limit(1.4826f*ma9_median(v),.8f,3.5f);
            }
            s->fast=s->slow=s->last=0.f;
        }
        return 0;
    }
    float rise=0.f, sum=0.f, lo=100.f, hi=-100.f;
    for(unsigned b=0;b<4;b++){
        float delta=x[b]-s->center[b];
        float z=ma9_limit(delta/s->scale[b],-5.f,10.f);
        f[16+b]=z;
        sum+=z;
        rise+=ma9_limit(delta,-10.f,18.f);
        if(z<lo)lo=z;
        if(z>hi)hi=z;
    }
    sum*=.25f;
    s->fast+=.53f*(sum-s->fast);
    s->slow+=.09f*(sum-s->slow);
    f[20]=sum;f[21]=lo;f[22]=hi-lo;f[23]=rise*.25f;
    f[24]=.5f*(f[18]+f[19]-f[16]-f[17]);
    f[25]=ma9_limit(lp_psd_db(raw[0])-db,-12.f,12.f);
    f[26]=sum-s->last;f[27]=s->fast;f[28]=s->slow;
    f[29]=s->fast-s->slow;f[30]=s->last;f[31]=hi;
    s->last=sum;
    /* Freeze on raised power. Recover downward after an active startup. */
    if(sum<.55f && s->fast<.7f && s->slow<.8f){
        float step=(sum< -1.f && s->fast< -.75f)?.095f:.006f;
        for(unsigned i=0;i<4;i++)s->center[i]+=step*ma9_limit(f[16+i],-2.f,2.f)*s->scale[i];
    }
    return 1;
}

typedef struct {
    ma9_local state;
    uint16_t last[5];
    float cached;
    uint8_t seen, valid;
} ma9_unit;
static ma9_unit ma9_channels[3];

static inline float ma9_score(const float *f){
    float m = -0x1.05ccee0000000p+0f;
    m += 0x1.e4a0740000000p-5f * f[16];
    m += 0x1.605f4c0000000p-3f * f[17];
    m += 0x1.170dec0000000p-5f * f[18];
    m += 0x1.8edf0e0000000p-4f * f[19];
    m += 0x1.735d360000000p-4f * f[20];
    m += 0x1.ff815a0000000p-3f * f[21];
    m += 0x1.5e814e0000000p-8f * f[22];
    m += 0x1.bc0a980000000p-5f * f[23];
    return .5f + .5f*m/(4.f+ma9_abs(m));
}
static inline void lp_activity_reset(void){
    volatile uint8_t *p=(volatile uint8_t*)ma9_channels;
    for(unsigned i=0;i<sizeof(ma9_channels);i++)p[i]=0;
}
/* counted=1 only once per counter-confirmed fresh 3x5 spectrum. */
static inline uint8_t lp_activity_v9_update(const t_core *core,int counted,float out[3]){
    uint8_t valid=0;
    for(unsigned c=0;c<3;c++){
        ma9_unit *s=&ma9_channels[c];
        int fresh=counted || !s->seen;
        for(unsigned b=0;b<5;b++){
            uint16_t code=core->emg_psd[0][c][b];
            fresh |= code!=s->last[b];
            s->last[b]=code;
        }
        if(fresh){
            float f[MA9_DIM];
            s->seen=1;
            s->valid=(uint8_t)ma9_encode(&s->state,s->last,f);
            s->cached=s->valid ? ma9_score(f) : 0.f;
        }
        out[c]=s->cached;
        valid|=(uint8_t)(s->valid<<c);
    }
    return valid;
}
static inline void lp_activity_predict_probabilities(const t_core *p_core,float out[LP_ACTIVITY_NUM_OUTPUTS]){
    (void)lp_activity_v9_update(p_core,0,out);
}
#endif
