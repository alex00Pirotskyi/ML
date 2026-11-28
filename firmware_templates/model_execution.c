/*
 * Single / double tap integration for model_execution() and test_air_touch_models().
 * Replaces the two functions in your file; put tap_gestures.h next to core_type_def.h.
 *
 * model_execution()        runs the TAP_SWIPE model and the tap rule, counts TAP / DOUBLE_TAP events
 * test_air_touch_models()  sends every counted event as HID clicks exactly once (no lost or repeated
 *                          events, even if model_execution() runs in an interrupt)
 * tap_gestures_restart()   call where the sensor stream (re)starts, next to lean_lite_features_reset()
 *
 * Final TAP model (MUDRA_TAP_RECIPE=final14): build with NEW_CLOAD_FEATURES 1 (the model reads
 * p_core->cload_lite.{rise10,fall10,range10,dev3,xm}) and call lean_lite_features_handler(&m_feat_core) once per
 * new EMG frame. The model runs after the 1.1 s warm-up, not after lean_lite_features_ready() (10.8 s): it was
 * trained and scored from frame 50 with the Lean-lite state reset at the stream start.
 *
 * Tap rule (tap_gestures.h): tap at 0.85 as trained; the 2nd tap of a double needs 0.60 inside 150-400 ms
 * after a dip below 0.20.
 *
 * HID: every tap is one click (press + release), sent at once. A double tap is the first click at the
 * first tap and a second click at the second tap, ~250 ms later, so the host's own double-click
 * detection sees a real double click, and single taps have no delay.
 * Fast taps (TG_CHAIN_TAPS 1): every accepted tap re-arms the 400 ms window, so in a series of fast taps
 * (4-5 per second) each next tap needs only 0.60 after a dip and gets its own click; no lockout.
 * With TG_REPORT_TAP_IMMEDIATELY 0 and TG_CHAIN_TAPS 0 instead, a single click waits 400 ms and a double
 * tap sends both clicks together at the second tap.
 */
#include <stdbool.h>
#include <stddef.h>
#ifndef TG_REPORT_TAP_IMMEDIATELY
    #define TG_REPORT_TAP_IMMEDIATELY (1)    /* HID clicks: report the 1st tap at once */
#endif
#ifndef TG_CHAIN_TAPS
    #define TG_CHAIN_TAPS (TG_REPORT_TAP_IMMEDIATELY) /* fast tap series: every tap counts */
#endif
#include "tap_gestures.h"

/* ---- millisecond clock -----------------------------------------------------------------------------
 * Best: your RTC / timer in ms, e.g. in the build:  -DGESTURE_NOW_MS()=my_rtc_ms()
 * Fallback: counts model_execution() calls; set MODEL_EXECUTION_PERIOD_US to the real call period. */
#ifndef GESTURE_NOW_MS
    #ifndef MODEL_EXECUTION_PERIOD_US
        #define MODEL_EXECUTION_PERIOD_US (4444u) /* one call per ACC sample at 225 Hz: CHECK */
    #endif
static uint32_t gesture_now_ms(void)
{
    static uint32_t ms, us;
    us += MODEL_EXECUTION_PERIOD_US;
    ms += us / 1000u;
    us %= 1000u;
    return ms;
}
    #define GESTURE_NOW_MS() gesture_now_ms()
#endif

/* The TAP model is trained and scored from EMG frame 50 (~1.1 s after a (re)start), with or without Lean-lite.
 * Only a model trained with MUDRA_USE_LEAN8=lite (absolute Lean-lite levels) needs TAP_WAIT_LEAN_LITE_READY 1. */
#define GESTURE_WARMUP_MS (1100u)
#ifndef TAP_WAIT_LEAN_LITE_READY
    #define TAP_WAIT_LEAN_LITE_READY (0)
#endif

static tg_state_t       m_tg;
static uint32_t         m_tg_start_ms;
static volatile bool    m_tg_restart = true;
static volatile uint8_t m_tap_count;        /* written only by model_execution() */
static volatile uint8_t m_double_tap_count;
static uint8_t          m_tap_sent;         /* written only by test_air_touch_models() */
static uint8_t          m_double_tap_sent;

void tap_gestures_restart(void)
{
    m_tg_restart = true;
}

void model_execution(void)
{
    const uint32_t now_ms = GESTURE_NOW_MS();   /* every call, so the fallback clock keeps running */

#if (NEW_CLOAD_FEATURES == 1) && (TAP_WAIT_LEAN_LITE_READY == 1)
    if (lean_lite_features_ready() == 0u)
    {
        m_tg_restart = true;
        return;
    }
#endif
    if (m_tg_restart)
    {
        m_tg_restart  = false;
        m_tg_start_ms = now_ms;
        tg_reset(&m_tg, now_ms);
    }
    if ((now_ms - m_tg_start_ms) < GESTURE_WARMUP_MS)
    {
        return;
    }

    int prob = tap_swipe_probability_q20(&m_feat_core);
    if (prob < 0)
    {
        prob = 0;
    }
    else if (prob > 20)
    {
        prob = 20;
    }

    switch (tg_update(&m_tg, (uint8_t) prob, now_ms))
    {
        case TG_TAP:
            m_tap_count++;
            break;
        case TG_DOUBLE_TAP:
            m_double_tap_count++;
            break;
        default:
            break;
    }
}

static void air_touch_click(void)
{
    air_touch_press_release_handler(true);
    air_touch_press_release_handler(false);
}

void test_air_touch_models(void)
{
    const uint8_t taps    = m_tap_count;         /* single-byte reads are atomic on Cortex-M */
    const uint8_t doubles = m_double_tap_count;

    if (p_gesture_ble_evt_handler == NULL)
    {
        m_tap_sent        = taps;                /* nobody listening: drop, don't replay later */
        m_double_tap_sent = doubles;
        return;
    }
    while (m_tap_sent != taps)                   /* 1st tap of anything: one click */
    {
        m_tap_sent++;
        air_touch_click();
    }
    while (m_double_tap_sent != doubles)         /* every next tap of a double / fast series */
    {
        m_double_tap_sent++;
#if (TG_REPORT_TAP_IMMEDIATELY == 0)
        air_touch_click();                       /* deferred mode: the 1st click was not sent yet */
#endif
        air_touch_click();
    }
}
