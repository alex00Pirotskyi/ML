/* Relative spectrum features. This file is compiled for offline extraction
 * and embedded verbatim in LP_ACTIVITY.h. Inputs are log power codes. */
#ifndef LP_PSD_FEATURES_H
#define LP_PSD_FEATURES_H
#include <stdint.h>

#define LP_PSD_COUNT 16
#define LP_PSD_BINS 112
#define LP_PSD_LOCK_FRAMES 92u

typedef struct {
    uint16_t hist[LP_PSD_BINS], count;
    float last, older, fast, slow, anchor, zone[4];
} lp_psd_channel_t;

/* Only the streaming API supplies contact decisions. Training and the
 * feature-array API operate on the underlying ungated regression. */
typedef struct {
    float previous_db, previous_low, level, variation, low, middle, noise, filtered;
    uint8_t seen, blocked, recovery, fit_bad, latched, active, held, falling;
    float plateau, support;
    uint8_t decline;
} lp_activity_contact_t;

typedef struct {
    lp_psd_channel_t channel[3];
    lp_activity_contact_t contact[3];
    uint16_t previous[3][5];
    uint8_t initialized;
    float cache[3][LP_PSD_COUNT];
} lp_activity_state_t;

static inline void lp_psd_reset(lp_activity_state_t *s)
{
    /* No memset or math runtime dependency on the microcontroller. */
    volatile uint8_t *p = (volatile uint8_t *)s;
    for (unsigned i = 0; i < sizeof(*s); ++i) p[i] = 0;
}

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

static inline void lp_psd_order(float *a, float *b)
{
    if (*a > *b) {
        float t = *a;
        *a = *b;
        *b = t;
    }
}

static inline void lp_psd_update(lp_psd_channel_t *s, const uint16_t raw[5], float *f, int hold)
{
    /* Drop the lowest zone. Weighted dB differences cancel fixed band
     * offsets. Emphasize zones 2 and 3 over the edges of the spectrum. */
    float v[4];
    for (unsigned z = 0; z < 4; ++z) {
        v[z] = lp_psd_db(raw[z+1]);
        f[12+z] = s->count ? v[z] - s->zone[z] : 0.f;
        s->zone[z] = v[z];
    }
    float db = ((v[0] + v[3]) + 2.f * (v[1] + v[2])) / 6.f;
    if (!s->count) s->last = s->older = s->slow = s->fast = db;
    float a = s->older, med = s->last, b = db;
    lp_psd_order(&a, &med);
    lp_psd_order(&med, &b);
    lp_psd_order(&a, &med);
    s->fast += .5f * (db - s->fast);
    s->slow += .1f * (db - s->slow);

    /* Stop moving the resting distribution during a sustained contraction.
     * Continue updating the live spectrum and the fast and slow envelopes. */
    if (!hold) {
        if (s->count >= 1024) {
            s->count = 0;
            for (unsigned j = 0; j < LP_PSD_BINS; ++j) {
                s->hist[j] >>= 1;
                s->count += s->hist[j];
            }
        }
        int bin = (int)(2.f * (med + 30.f));
        if (bin < 0) bin = 0;
        if (bin >= LP_PSD_BINS) bin = LP_PSD_BINS - 1;
        ++s->hist[bin];
        ++s->count;
    }
    unsigned q = 0, cumulative = s->hist[0];
    while (cumulative <= (s->count - 1u)/20u) cumulative += s->hist[++q];
    float floor_db = .5f * q - 29.75f;
    while (cumulative <= (s->count - 1u)/2u) cumulative += s->hist[++q];
    float center = .5f * q - 29.75f;
    if (s->count <= 46 || floor_db < s->anchor) s->anchor = floor_db;
    else if (!hold && floor_db > s->anchor) s->anchor += .002f;

    f[0] = db - floor_db;
    f[1] = med - floor_db;
    f[2] = s->last - floor_db;
    f[3] = s->older - floor_db;
    f[4] = s->fast - floor_db;
    f[5] = s->slow - floor_db;
    f[6] = db - s->last;
    f[7] = db - s->slow;
    f[8] = db - center;
    f[9] = center - floor_db;
    f[10] = db - s->anchor;
    f[11] = med - s->anchor;
    s->older = s->last;
    s->last = db;
}

static inline void lp_psd_step(lp_activity_state_t *s, const uint16_t raw[3][5],
                               float features[3][LP_PSD_COUNT])
{
    /* Logging may repeat the latest spectrum on intervening IMU rows. */
    int fresh = !s->initialized;
    for (unsigned c = 0; c < 3; ++c)
        for (unsigned z = 0; z < 5; ++z) {
            fresh |= s->previous[c][z] != raw[c][z];
            s->previous[c][z] = raw[c][z];
        }
    s->initialized = 1;
    for (unsigned c = 0; c < 3; ++c) {
        if (fresh && !s->contact[c].blocked)
            lp_psd_update(&s->channel[c], raw[c], s->cache[c], s->contact[c].held >= LP_PSD_LOCK_FRAMES);
        for (unsigned j = 0; j < LP_PSD_COUNT; ++j) features[c][j] = s->cache[c][j];
    }
}
#endif /* LP_PSD_FEATURES_H */
