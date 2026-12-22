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
