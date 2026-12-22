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
