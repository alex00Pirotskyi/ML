/* A single stream. Bands 1..4 carry the recruitment signal. */
#define TH_DIM 32
typedef struct {
    float floor[3][4], anchor[3][4], rest[3][4], fast[3][4], slow[3][4], onset[3][4];
    float history[16][3][4];
    uint32_t last, down;
    uint8_t head, used, tracking, low, seen;
} tap_hold_state;

static inline void tap_hold_reset(tap_hold_state *s) {
    volatile uint8_t *p=(volatile uint8_t*)s;
    for (unsigned i=0;i<sizeof(*s);++i)p[i]=0;
}
static inline void tap_hold_cancel(tap_hold_state *s) {s->tracking=0; s->low=0;}
/* External confirmed down only. A repeated confirmation cannot extend a hold. */
static inline int tap_hold_begin(tap_hold_state *s,uint32_t ms) {
    if(s->tracking || s->used<12 || ms-s->last>150u) return 0;
    for(unsigned c=0;c<3;c++) for(unsigned b=0;b<4;b++) {
        float v=0.f;
        for(unsigned j=0;j<6;j++) v+=s->history[(s->head+16-s->used+j)%16][c][b];
        s->anchor[c][b]=s->floor[c][b];
        s->rest[c][b]=v/6.f;
        s->onset[c][b]=s->fast[c][b];
        s->slow[c][b]=s->fast[c][b];
    }
    s->down=ms; s->tracking=1; s->low=0;
    return 1;
}
static inline int tap_hold_expired(const tap_hold_state *s,uint32_t ms) {
    return s->tracking && (ms-s->last>150u || ms-s->down>=75000u);
}
static inline float th_abs(float z) {return z<0.f?-z:z;}
static inline float th_min(float x,float y) {return x<y?x:y;}
static inline float th_max(float x,float y) {return x>y?x:y;}
/* Sorting the channels gives the same features on either hand. */
static inline void th_sort(float *f,float x,float y,float z) {
    float lo=th_min(x,y), hi=th_max(x,y);
    f[0]=th_max(hi,z); f[1]=th_min(hi,th_max(lo,z)); f[2]=th_min(lo,z);
}
static inline void th_features(tap_hold_state *s,const uint16_t psd[3][5],uint32_t ms,float *out) {
    float stat[10][3],shape=0.f,peak=0.f;
    if(s->seen && ms-s->last>150u) tap_hold_reset(s);
    s->last=ms;
    for(unsigned c=0;c<3;c++) {
        const uint16_t *raw=psd[c];
        float db=0.f,rise=0.f,fall=0.f,high=0.f,near=0.f,amp=0.f,drift=0.f,range=0.f,band=0.f,level=0.f;
        for(unsigned b=0;b<4;b++) {
            float x=th_db(raw[b+1]);
            s->history[s->head][c][b]=x;
            float f=s->seen?s->fast[c][b]+.42f*(x-s->fast[c][b]):x;
            s->fast[c][b]=f;
            float base=s->floor[c][b];
            float e=f-base;
            /* A bounded, asymmetric floor can recover when the pre-tap was already active. */
            s->floor[c][b]=s->seen?base+(e<0.f?.16f*th_max(-4.f,e):.009f*th_min(3.f,e)):f;
            if(!s->tracking) continue;
            float slow=s->slow[c][b];
            s->slow[c][b]+=.055f*(f-slow);
            if(ms-s->down<120u)s->onset[c][b]+=.28f*(f-s->onset[c][b]);
            float r=f-s->rest[c][b],a=s->onset[c][b]-s->rest[c][b];
            db+=f;rise+=r;fall+=f-slow;near+=th_abs(r);amp+=a;drift+=th_abs(f-slow);
            high+=th_min(6.f, f-s->anchor[c][b]);
            band+=th_min(6.f, f-s->floor[c][b]);
            range+=th_abs(f-x);
            level+=r*th_max(a,0.f);
        }
        if(!s->tracking)continue;
        stat[0][c]=rise*.25f; stat[1][c]=db*.25f; stat[2][c]=fall*.25f;
        stat[3][c]=near*.25f; stat[4][c]=(rise-amp)*.25f;
        stat[5][c]=drift*.25f;stat[6][c]=high*.5f;stat[7][c]=range*.25f;
        stat[8][c]=band*.5f; stat[9][c]=th_db(raw[0])-db*.25f;
        shape+=level;peak+=th_max(amp,0.f);
    }
    s->head=(s->head+1)%16;
    if(s->used<16)s->used++;
    s->seen=1;
    if(s->tracking) {
        for(unsigned j=0;j<10;j++) th_sort(out+3*j,stat[j][0],stat[j][1],stat[j][2]);
        out[30]=shape/(4.f+peak);out[31]=peak/12.f;
    }
}
