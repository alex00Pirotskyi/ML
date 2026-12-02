/*
 * tap_gestures.h - taps from the TAP model's score, counted in model runs only: no clock, no time windows.
 *
 * Call tg_update() once per model run with the Q20 TAP score (0..20). It returns TG_TAP (send one click) or TG_NONE.
 *
 *   1. tap:      the mean of the last TG_WINDOW_RUNS (4) scores reaches TG_FIRE_Q20 (0.85).
 *   2. re-arm:   after a tap the mean must fall below TG_REARM_Q20 (0.50) before the next tap can come,
 *                so one tap is one click.
 *   3. next tap: a tap within TG_SECOND_RUNS (120) model runs of the last one (~0.5 s at 225 runs a second)
 *                needs only TG_SECOND_Q20 (0.70): the 2nd tap of a double and the taps of a fast series score a
 *                little lower than a first tap. TG_SECOND_RUNS 0: every tap needs TG_FIRE_Q20.
 *
 * A double tap is two TG_TAP, i.e. two clicks; the host's double-click detection does the rest.
 *
 * Replaces the rule used up to 2026-12-02 (the score held 4 runs in a row at FIRE; a 2nd tap only 150-400 ms after
 * the 1st, after a dip below 0.20, held 4 runs at SECOND; a lockout; a ms clock). Held-out replay at the same
 * false-tap rate: 1-2 points more taps, 1-3 points more fast taps, as many double taps or more, 1-2 points more
 * single taps with an extra click (research/gesture/TAP_GESTURES.md).
 *
 * Integer only, 8 bytes of state (TG_WINDOW_RUNS 4), no calls. Host twin: research/gesture/tap_gestures.py
 * (bit-exact, tested).
 */
#ifndef TAP_GESTURES_H
#define TAP_GESTURES_H

#include <stdint.h>

#ifndef TG_WINDOW_RUNS
    #define TG_WINDOW_RUNS (4u) /* the mean of this many model runs decides */
#endif
#ifndef TG_FIRE_Q20
    #define TG_FIRE_Q20 (17u) /* 0.85: a tap (the mean of the last TG_WINDOW_RUNS scores) */
#endif
#ifndef TG_SECOND_Q20
    #define TG_SECOND_Q20 (14u) /* 0.70: a tap within TG_SECOND_RUNS runs of the last one */
#endif
#ifndef TG_SECOND_RUNS
    #define TG_SECOND_RUNS (120u) /* model runs (~0.5 s at 225 a second); 0: every tap needs TG_FIRE_Q20 */
#endif
#ifndef TG_REARM_Q20
    #define TG_REARM_Q20 (10u) /* 0.50: after a tap the mean must fall below this before the next tap */
#endif
#if (TG_WINDOW_RUNS < 1) || (TG_WINDOW_RUNS > 32)
    #error "TG_WINDOW_RUNS: 1..32 model runs"
#endif
#if (TG_REARM_Q20 < 1) || (TG_REARM_Q20 >= TG_SECOND_Q20) || (TG_SECOND_Q20 > TG_FIRE_Q20)
    #error "1 <= TG_REARM_Q20 < TG_SECOND_Q20 <= TG_FIRE_Q20"
#endif
#if (TG_SECOND_RUNS > 65534)
    #error "TG_SECOND_RUNS: 0..65534 model runs"
#endif

typedef enum {
    TG_NONE = 0,
    TG_TAP,
    TG_DOUBLE_TAP, /* not returned any more (a double tap is two TG_TAP); kept so that code naming it compiles */
} tg_event_t;

typedef struct {
    uint8_t  q[TG_WINDOW_RUNS]; /* the last TG_WINDOW_RUNS scores */
    uint8_t  i;                 /* where the next score goes */
    uint8_t  armed;             /* a tap may come: none yet, or the mean fell below TG_REARM_Q20 since the last one */
    uint16_t since;             /* model runs since the last tap (stops at 0xFFFF) */
} tg_state_t;

/* Call when the sensor stream (re)starts or the model is gated off. */
static inline void tg_reset(tg_state_t* s)
{
    uint8_t k;

    for (k = 0u; k < (uint8_t) TG_WINDOW_RUNS; k++)
    {
        s->q[k] = 0u;
    }
    s->i     = 0u;
    s->armed = 1u;
    s->since = 0xFFFFu; /* no tap yet */
}

static inline tg_event_t tg_update(tg_state_t* s, uint8_t q)
{
    uint32_t sum = 0u;
    uint32_t thr;
    uint8_t  k;

    s->q[s->i] = q; /* the last TG_WINDOW_RUNS scores */
    s->i++;
    if (s->i >= (uint8_t) TG_WINDOW_RUNS)
    {
        s->i = 0u;
    }
    for (k = 0u; k < (uint8_t) TG_WINDOW_RUNS; k++)
    {
        sum += s->q[k];
    }
    if (s->since < 0xFFFFu)
    {
        s->since++;
    }
    if ((s->armed == 0u) && (sum < (uint32_t) (TG_WINDOW_RUNS * TG_REARM_Q20)))
    {
        s->armed = 1u; /* the score fell back: ready for the next tap */
    }
    thr = ((uint32_t) s->since <= (uint32_t) TG_SECOND_RUNS) ? (uint32_t) TG_SECOND_Q20 : (uint32_t) TG_FIRE_Q20;
    if ((s->armed != 0u) && (sum >= (uint32_t) TG_WINDOW_RUNS * thr))
    {
        s->armed = 0u;
        s->since = 0u;
        return TG_TAP;
    }
    return TG_NONE;
}

#endif /* TAP_GESTURES_H */
