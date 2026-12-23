/* Every persistent field belongs to a single electrode. */
#define MA9_WARM 32
#ifdef MA9_PSD_LITE
#define MA9_DIM 105
#else
#define MA9_DIM 100
#endif
typedef struct {
    float init[4][MA9_WARM], center[4], scale[4], fast, slow, last;
    float history[9][6];
    uint8_t used, head;
    lp_psd_channel_t prior;
#ifdef MA9_PSD_LITE
    ma9_lite_state lite;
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
/* Causal per-electrode log-PSD differences. Seed missing lags with the first
 * fresh observation and fill the ring during the 32-spectrum warmup. */
static inline void ma9_history(ma9_local *s, const uint16_t *raw, const float x[4], float db, float *f){
    unsigned head=s->used ? (s->head+1u)%9u : 0u;
    float *now=s->history[head];
    now[0]=lp_psd_db(raw[0]);
    for(unsigned b=1;b<5;b++) now[b]=x[b-1];
    now[5]=db;
    s->head=(uint8_t)head;
    if(s->used<MA9_WARM) return;
    unsigned k=32;
    for(unsigned b=0;b<5;b++) f[k++]=now[b];
    for(unsigned b=0;b<4;b++) f[k++]=x[b]-s->center[b];
    for(unsigned b=0;b<4;b++) f[k++]=s->scale[b];
    for(unsigned b=0;b<4;b++) for(unsigned j=b+1;j<4;j++) f[k++]=x[j]-x[b];
    for(unsigned lag=1;lag<=8;lag*=2){
        const float *old=s->history[(head+9u-lag)%9u];
        for(unsigned b=0;b<6;b++) f[k++]=now[b]-old[b];
        f[k++]=(db-old[5])/(1.f+ma9_abs(db)+ma9_abs(old[5]));
    }
    float sum=0.f,sq=0.f,lo=db,hi=db,change=0.f,last=db;
    for(unsigned i=0;i<9;i++){
        float v=s->history[(head+9u-i)%9u][5];
        sum+=v;
        sq+=v*v;
        if(v<lo)lo=v;
        if(v>hi)hi=v;
        change+=ma9_abs(v-last);
        last=v;
        if(i==2 || i==4 || i==8){
            float mean=sum/(i+1u);
            f[k++]=mean;
            f[k++]=ma9_limit(sq/(i+1u)-mean*mean,0.f,10000.f);
            f[k++]=hi-lo;
            f[k++]=db-lo;
            f[k++]=hi-db;
            f[k++]=db-mean;
            f[k++]=change/i;
        }
    }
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
        s->prior.count=0;
        for(unsigned j=0;j<LP_PSD_BINS;j++)s->prior.hist[j]=0;
        return 0;
    }
#ifdef MA9_PSD_LITE
    ma9_lite_update(&s->lite,db,s->used==0,s->used>=MA9_WARM?f+100:0);
#endif
    ma9_history(s,raw,x,db,f);
    lp_psd_update(&s->prior,raw,f,0);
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
