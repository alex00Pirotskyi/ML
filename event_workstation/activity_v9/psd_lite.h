/* V10.2. One history per electrode. Input is the same log PSD level used
 * for local differences. Advance only on a fresh, usable spectrum. */
#define MA9_PSD_LITE 1
typedef struct {
    float low[9], high[9];
    float floor, peak, previous_low, previous_high;
    float mean, deviation;
    uint8_t head, filled, count;
} ma9_lite_state;

static inline void ma9_lite_update(ma9_lite_state *s,float db,int first,float *out){
    if(first){
        s->head=s->filled=s->count=0;
        s->mean=db;
        s->deviation=0.f;
    }
    if(!s->count)s->floor=s->peak=db;
    if(db<s->floor)s->floor=db;
    if(db>s->peak)s->peak=db;
    float lo=s->floor,hi=s->peak;
    if(s->filled){
        if(s->previous_low<lo)lo=s->previous_low;
        if(s->previous_high>hi)hi=s->previous_high;
    }
    s->mean+=(db-s->mean)*(1.f/128.f);
    float xm=db-s->mean;
    s->deviation+=((xm<0.f?-xm:xm)-s->deviation)*(1.f/128.f);
    if(out){
        out[0]=db-lo;            /* rise10 */
        out[1]=hi-db;            /* fall10 */
        out[2]=hi-lo;            /* range10 */
        out[3]=8.f*s->deviation; /* dev3 */
        out[4]=xm;
    }
    /* Include the closing observation before evicting the oldest block. */
    if(++s->count==46u){
        s->low[s->head]=s->previous_low=s->floor;
        s->high[s->head]=s->previous_high=s->peak;
        if(++s->head==9u)s->head=0;
        if(s->filled<9u)s->filled++;
        for(unsigned i=0;i<s->filled;i++){
            if(s->low[i]<s->previous_low)s->previous_low=s->low[i];
            if(s->high[i]>s->previous_high)s->previous_high=s->high[i];
        }
        s->count=0;
    }
}
