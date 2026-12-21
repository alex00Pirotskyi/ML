/* Host-only round-trip example with artificial contact, motion and power.
 * The ARM object is a footprint example. It requires a real queue_copy sink.
 * In firmware observe the existing call sites instead of running a second handler. */
#include "LP_ACTIVITY.h"
#include "pressure_release_v6.h"
#include "lp_bench_build.h"
#ifdef __arm__
extern void queue_copy(const void *, unsigned);
#define LP_BENCH_SINK(p,n) queue_copy((p),(n))
#else
#include <stdio.h>
#define LP_BENCH_SINK(p,n) fwrite(p,n,1,stdout)
#endif
#include "lp_bench_capture.h"
static lp_bench_state stream;
static int8_t hist[4][20];
static uint32_t prediction;
static float out[3];
static int pressed;

void begin(void) {
    lp_activity_reset();
    lp_bench_begin(&stream);
    lp_bench_contact(&stream,0,0);
}
void contact(uint32_t us, uint8_t a) {lp_bench_contact(&stream, us, a);}
void adc(uint32_t us, int32_t x) {lp_bench_adc(&stream,us,x,-x,10);}
void imu(uint32_t us, int16_t v[6]) {lp_bench_imu(&stream,us,v);}
void update(uint32_t us, t_core *core, int fresh, int tap, int edge) {
    if (fresh) {
        uint16_t aligned[15];
        for (int i=0;i<15;++i)aligned[i]=core->emg_psd[0][i/5][i%5];
        uint32_t id=lp_bench_spectrum(&stream,us,aligned);
        lp_activity_predict_probabilities(core,out);
        prediction=lp_bench_predicted(&stream,us,id,out);
    }
    for(int j=0;j<4;++j){
        for(int k=19;k>0;--k)hist[j][k]=hist[j][k-1];
        hist[j][0] = j==3?tap:(int8_t)(out[j]*100.f);
    }
    if(edge)pressed=1;
    int up=pressure_release_handler_model(hist[0],hist[1],hist[2],hist[3],20,pressed);
    if(up)pressed=0;
    lp_bench_update(&stream,us,prediction,hist[0][0],hist[1][0],hist[2][0],tap,
                    edge,pressed,up?pressure_release_model_last_reason():0);
}
void end(uint32_t us) {lp_bench_end(&stream,us);}
#ifndef __arm__
int main(void) {
    t_core core={0};int16_t motion[6]={1,2,3,-1,-2,-3};
    begin();
    for (int i=0;i<1050;++i) {
        uint32_t us=1000000ull*i/150;
        if(i==300||i==750)contact(us,i==300);
        int gain=(i>=288 && i<750)?(i<315?2+(i-288)/3:12):(i>=750 && i<783?12-(i-750)/3:1);
        for(int c=0;c<3;++c)for(int z=0;z<5;++z)
            core.emg_psd[0][c][z]=(200+(i+c+z)%15)*(z?gain:1);
        imu(us,motion);update(us,&core,i%3==0,(i==301||i==302)?20:0,i==302);
        for(int j=0;j<4;++j)adc(us+1666*j,i);
    }
    end(7000000);
}
#endif
