#pragma once

/*
 * Mudra core + Claude Lean-lite integer EMG context features (replaces Lean-8).
 *
 * Call lean_lite_features_handler(&m_feat_core) ONCE per new EMG feature frame (~46.3 Hz), not per
 * ACC tick, AFTER this frame's WL is computed (it reads only p_core->wl):
 *
 *     emg_estimate_wl();
 *     emg_estimate_rms();
 *     psd_estemate_psd_mean(...);
 *     lean_lite_features_handler(&m_feat_core);
 *
 * Final TAP model (MUDRA_TAP_RECIPE=final14 / final14obs, "Lean-lite diff"): it is trained and scored from EMG
 * frame 50 (~1.1 s after a reset) with these fields computed from the reset, so run it after the 1.1 s warm-up and
 * do NOT wait for lean_lite_features_ready(). Call lean_lite_features_reset() when the sensor stream restarts
 * (together with the tap rule's restart).
 *
 * 15 int16 model inputs, p_core->cload_lite.<field>[CH1..CH3], with L = log2(WL + 1) in Q8 (256 = one octave),
 * lo / hi = floor / peak of L over the last ~9-10 s (1 s blocks):
 *   rise10  L - lo        how far above the recent floor                      Q8, >= 0
 *   fall10  hi - L        how far below the recent peak                       Q8, >= 0
 *   range10 hi - lo       the recent dynamic range                            Q8, >= 0
 *   dev3    running mean of |L - running mean of L|, time constant 128 frames (~2.8 s), x8   Q8
 *   xm      L - running mean of L (signed; the mean dev3 uses)                Q8
 * Only differences of log levels, so an EMG gain change (band moved, other person) cancels out. These are exactly
 * the inputs the trainer offers the TAP model (MUDRA_TAP_LITE=diff); the absolute levels min10 / max10 / d01 of
 * the older Lean-lite models are gone.
 *
 * Integer only: no float, no division, no libm, no 64-bit math. CMSIS: __CLZ (log), __SSAT
 * (saturation), arm_min_q15 / arm_max_q15 (once per second, when a block closes). Private state 164 bytes,
 * about 200 instructions per EMG frame on a Cortex-M4 (Lean-8: ~1,600, worst case ~12,800).
 *
 * Bit-exact with the trainer's emulator (research/gesture/generate_lean_lite_features.py, lite_diff_per_frame)
 * and with research/gesture/firmware/lean_lite.h for these fields. Models trained with MUDRA_USE_LEAN8=lite
 * (min10 / max10 / d01) or on Lean-8 (p_core->cload_lean_8) do not compile against this header.
 *
 * One private shared state per C translation unit. This is for ONE sensor stream; call from a single
 * firmware module.
 */

#include "arm_math.h" /* CMSIS-DSP (arm_min_q15, arm_max_q15) + CMSIS-Core intrinsics (__CLZ, __SSAT) */

#include <math.h> /* retained for compatibility; nothing here uses it */
#include <stdint.h>
#include <string.h>

#define CORE_DEFINE

typedef enum { X, Y, Z } e_xyz;
typedef enum { CH1, CH2, CH3 } e_123;

#include "psd_configuration_table.h"

typedef float32_t (*f_psd_ratio)(const uint16_t ref, const uint16_t den);
typedef int16_t (*f_psd_diff)(const uint16_t ref, const uint16_t den);

#ifndef NEW_CLOAD_FEATURES
    #define NEW_CLOAD_FEATURES (1)
#endif

#if NEW_CLOAD_FEATURES == 1

// #if NUM_EMG_ZONES < 2
//     #error "Lean-lite reads EMG PSD zones 0 and 1"
// #endif

    #define LEAN_LITE_BLOCK_FRAMES (46u) /* frames per min/max block: ~0.99 s at 46.3 EMG frames/s */
    #define LEAN_LITE_BLOCKS       (10u) /* window = the current block + the 9 previous complete blocks */
    #define LEAN_LITE_RING         (LEAN_LITE_BLOCKS - 1u)
    #define LEAN_LITE_EMA_SHIFT    (7u)   /* running mean / deviation: time constant 2^7 = 128 frames */
    #define LEAN_LITE_DEV_SHIFT    (4u)   /* dev3 = deviation accumulator >> 4 (= mean |L - mean| x 8) */
    #define LEAN_LITE_READY_FRAMES (500u) /* frames after a reset; only older lite models waited for it */

/* The 15 model inputs (30 bytes, the same size as before). */
typedef struct {
    int16_t rise10[3];
    int16_t fall10[3];
    int16_t range10[3];
    int16_t dev3[3];
    int16_t xm[3];
} t_cload_lite;

#endif /* NEW_CLOAD_FEATURES */

typedef struct {
    acc_psd_type acc_psd[ACC_PSD_HISTORY_SIZE][3][NUM_ACC_ZONES];
    acc_psd_type acc_psd_mean[3][NUM_ACC_ZONES];
    emg_psd_type emg_psd[EMG_PSD_HISTORY_SIZE][3][NUM_EMG_ZONES];
    emg_psd_type emg_psd_mean[3][NUM_EMG_ZONES];
    int8_t       acc_rate[3][NUM_ACC_ZONES];

    const f_psd_ratio ratio;
    const f_psd_diff  diff;

    emg_wl_type  wl[3];
    emg_wl_type  wl_head[3];
    emg_wl_type  wl_tail[3];
    emg_rms_type rms[3];

#if NEW_CLOAD_FEATURES == 1
    t_cload_lite cload_lite;
#endif
} __attribute__((packed)) t_core;

#if NEW_CLOAD_FEATURES == 1

    #if !defined(LEAN_LITE_HOST)
        /* Target: CMSIS from arm_math.h. */
        #define LEAN_LITE_CLZ(x)    ((uint32_t) __CLZ(x))       /* one CLZ instruction */
        #define LEAN_LITE_SSAT16(x) ((int16_t) __SSAT((x), 16)) /* one SSAT instruction */
        #define LEAN_LITE_MIN_Q15(p, n, r)       \
            do                                   \
            {                                    \
                uint32_t i_;                     \
                arm_min_q15((p), (n), (r), &i_); \
            } while (0)
        #define LEAN_LITE_MAX_Q15(p, n, r)       \
            do                                   \
            {                                    \
                uint32_t i_;                     \
                arm_max_q15((p), (n), (r), &i_); \
            } while (0)
    #else
/* Host build (offline parity test only): the same arithmetic without CMSIS. */
static inline uint32_t lean_lite_host_clz(uint32_t x)
{
    return x ? (uint32_t) __builtin_clz(x) : 32u;
}
static inline int16_t lean_lite_host_ssat16(int32_t x)
{
    return (int16_t) (x > 32767 ? 32767 : (x < -32768 ? -32768 : x));
}
static inline void lean_lite_host_min(const int16_t* p, uint32_t n, int16_t* r)
{
    int16_t m = p[0];
    for (uint32_t i = 1u; i < n; ++i)
        m = p[i] < m ? p[i] : m;
    *r = m;
}
static inline void lean_lite_host_max(const int16_t* p, uint32_t n, int16_t* r)
{
    int16_t m = p[0];
    for (uint32_t i = 1u; i < n; ++i)
        m = p[i] > m ? p[i] : m;
    *r = m;
}
        #define LEAN_LITE_CLZ(x)           lean_lite_host_clz(x)
        #define LEAN_LITE_SSAT16(x)        lean_lite_host_ssat16(x)
        #define LEAN_LITE_MIN_Q15(p, n, r) lean_lite_host_min((p), (n), (r))
        #define LEAN_LITE_MAX_Q15(p, n, r) lean_lite_host_max((p), (n), (r))
    #endif

/* Private state, 164 bytes. All zero = reset. */
typedef struct {
    int16_t  ring_min[3][LEAN_LITE_RING]; /* per complete block: min / max of L */
    int16_t  ring_max[3][LEAN_LITE_RING];
    int16_t  cur_min[3]; /* the current (partial) block */
    int16_t  cur_max[3];
    int16_t  agg_min[3]; /* over the complete blocks in the ring */
    int16_t  agg_max[3];
    int32_t  mean_acc[3]; /* running mean of L, x 2^EMA_SHIFT (always >= 0) */
    int32_t  dev_acc[3];  /* running mean of |L - mean|, x 2^EMA_SHIFT (always >= 0) */
    uint16_t in_block;    /* frames already in the current block */
    uint16_t ring_fill;   /* complete blocks in the ring (<= LEAN_LITE_RING) */
    uint16_t ring_head;   /* next ring slot */
    uint16_t seen;        /* frames since reset, saturates at LEAN_LITE_READY_FRAMES */
} lean_lite_state_t;

static inline lean_lite_state_t* lean_lite_state(void)
{
    /* Local static avoids external linkage and is zero initialized at boot. */
    static lean_lite_state_t state;
    return &state;
}

/* Call when the sensor stream restarts or the band is reattached. */
static inline void lean_lite_features_reset(void)
{
    (void) memset(lean_lite_state(), 0, sizeof(lean_lite_state_t));
}

/* True after 500 frames (~10.8 s). Not a gate for the final TAP model (it runs from the 1.1 s warm-up). */
static inline uint8_t lean_lite_features_ready(void)
{
    return (uint8_t) (lean_lite_state()->seen >= LEAN_LITE_READY_FRAMES);
}

/* L = log2(wl + 1) in Q8: integer part from CLZ, fraction = the 8 bits after the leading one
 * (piecewise-linear log2, max error 0.086 octave, exact at powers of two). Range 0..8191. */
static inline int32_t lean_lite_log2_q8(uint32_t wl)
{
    const uint32_t v = wl + (uint32_t) (wl != 0xFFFFFFFFu); /* wl + 1 without wrapping; >= 1 */
    const uint32_t n = 31u - LEAN_LITE_CLZ(v);              /* floor(log2(v)), 0..31 */
    return (int32_t) ((n << 8) | (((v << (31u - n)) >> 23) & 0xFFu));
}

static inline void lean_lite_features_handler(t_core* p_core)
{
    if (p_core == (t_core*) 0)
    {
        return;
    }
    lean_lite_state_t* s     = lean_lite_state();
    const uint8_t      first = (uint8_t) (s->seen == 0u);
    t_cload_lite       out;

    for (uint32_t ch = 0u; ch < 3u; ++ch)
    {
        const int32_t x = lean_lite_log2_q8((uint32_t) p_core->wl[ch]);

        /* lo / hi (floor / peak of L): current block (running) and the 9 complete blocks before it. */
        if (s->in_block == 0u)
        {
            s->cur_min[ch] = (int16_t) x;
            s->cur_max[ch] = (int16_t) x;
        }
        else
        {
            if (x < s->cur_min[ch])
            {
                s->cur_min[ch] = (int16_t) x;
            }
            if (x > s->cur_max[ch])
            {
                s->cur_max[ch] = (int16_t) x;
            }
        }
        int32_t lo = s->cur_min[ch];
        int32_t hi = s->cur_max[ch];
        if (s->ring_fill != 0u)
        {
            if (s->agg_min[ch] < lo)
            {
                lo = s->agg_min[ch];
            }
            if (s->agg_max[ch] > hi)
            {
                hi = s->agg_max[ch];
            }
        }

        /* dev3: exponential running mean and mean absolute deviation, shifts only. */
        if (first)
        {
            s->mean_acc[ch] = x << LEAN_LITE_EMA_SHIFT;
            s->dev_acc[ch]  = 0;
        }
        s->mean_acc[ch] += x - (s->mean_acc[ch] >> LEAN_LITE_EMA_SHIFT);
        const int32_t xm = x - (s->mean_acc[ch] >> LEAN_LITE_EMA_SHIFT);
        const int32_t d  = (xm < 0) ? -xm : xm;
        s->dev_acc[ch] += d - (s->dev_acc[ch] >> LEAN_LITE_EMA_SHIFT);

        out.rise10[ch]  = (int16_t) (x - lo);
        out.fall10[ch]  = (int16_t) (hi - x);
        out.range10[ch] = (int16_t) (hi - lo);
        out.dev3[ch]    = LEAN_LITE_SSAT16(s->dev_acc[ch] >> LEAN_LITE_DEV_SHIFT);
        out.xm[ch]      = LEAN_LITE_SSAT16(xm);
    }

    /* Close the block once per ~second: push it into the ring and re-aggregate (CMSIS-DSP min/max). */
    if (++s->in_block >= LEAN_LITE_BLOCK_FRAMES)
    {
        const uint16_t head = s->ring_head;
        for (uint32_t ch = 0u; ch < 3u; ++ch)
        {
            s->ring_min[ch][head] = s->cur_min[ch];
            s->ring_max[ch][head] = s->cur_max[ch];
        }
        s->ring_head = (uint16_t) ((head + 1u) % LEAN_LITE_RING);
        if (s->ring_fill < LEAN_LITE_RING)
        {
            s->ring_fill++;
        }
        for (uint32_t ch = 0u; ch < 3u; ++ch)
        {
            LEAN_LITE_MIN_Q15(s->ring_min[ch], s->ring_fill, &s->agg_min[ch]);
            LEAN_LITE_MAX_Q15(s->ring_max[ch], s->ring_fill, &s->agg_max[ch]);
        }
        s->in_block = 0u;
    }
    if (s->seen < LEAN_LITE_READY_FRAMES)
    {
        s->seen++;
    }

    p_core->cload_lite = out; /* one copy into the packed t_core */
}

#else /* NEW_CLOAD_FEATURES disabled */
/* Leave the user's loop code buildable if experimental features are off. */
static inline void    lean_lite_features_reset(void) {}
static inline uint8_t lean_lite_features_ready(void)
{
    return 0u;
}
static inline void lean_lite_features_handler(t_core* p_core)
{
    (void) p_core;
}
#endif