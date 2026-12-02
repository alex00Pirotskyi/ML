/*
 * Tap integration for model_execution() and test_air_touch_models().
 * Replaces the two functions in your file; put tap_gestures.h next to core_type_def.h.
 *
 * model_execution()        runs the TAP_SWIPE model and the tap rule, counts taps
 * test_air_touch_models()  sends one HID click per counted tap, exactly once (no lost or repeated clicks, even if
 *                          model_execution() runs in an interrupt)
 * tap_gestures_restart()   call where the sensor stream (re)starts, next to lean_lite_features_reset()
 *
 * Final TAP model (MUDRA_TAP_RECIPE=final14): build with NEW_CLOAD_FEATURES 1 (the model reads
 * p_core->cload_lite.{rise10,fall10,range10,dev3,xm}) and call lean_lite_features_handler(&m_feat_core) once per
 * new EMG frame. The model runs after the 1.1 s warm-up, not after lean_lite_features_ready() (10.8 s): it was
 * trained and scored from frame 50 with the Lean-lite state reset at the stream start.
 *
 * Tap rule (tap_gestures.h): a tap when the mean of the last 4 scores reaches 0.85; after a tap the mean must fall
 * below 0.50 first; a tap within 120 model runs of the last one needs only 0.70. Model runs only, no clock.
 *
 * HID: every tap is one click (press + release), sent at once. A double tap is two clicks ~250 ms apart, so the
 * host's own double-click detection sees a real double click, and single taps have no delay.
 */
#include <stdbool.h>
#include <stddef.h>
#include "tap_gestures.h"

/* The TAP model is trained and scored from EMG frame 50 (~1.1 s after a (re)start), with or without Lean-lite: the
 * tap rule starts GESTURE_WARMUP_RUNS model runs after a (re)start (248 = 1.1 s at 225 runs a second; no clock).
 * Only a model trained with MUDRA_USE_LEAN8=lite (absolute Lean-lite levels) needs TAP_WAIT_LEAN_LITE_READY 1. */
#ifndef GESTURE_WARMUP_RUNS
    #define GESTURE_WARMUP_RUNS (248u)
#endif
#ifndef TAP_WAIT_LEAN_LITE_READY
    #define TAP_WAIT_LEAN_LITE_READY (0)
#endif

static tg_state_t       m_tg;
static uint16_t         m_tg_runs;          /* model runs since the (re)start, up to GESTURE_WARMUP_RUNS */
static volatile bool    m_tg_restart = true;
static volatile uint8_t m_tap_count;        /* written only by model_execution() */
static uint8_t          m_tap_sent;         /* written only by test_air_touch_models() */

void tap_gestures_restart(void)
{
    m_tg_restart = true;
}

void model_execution(void)
{
#if (NEW_CLOAD_FEATURES == 1) && (TAP_WAIT_LEAN_LITE_READY == 1)
    if (lean_lite_features_ready() == 0u)
    {
        m_tg_restart = true;
        return;
    }
#endif
    if (m_tg_restart)
    {
        m_tg_restart = false;
        m_tg_runs    = 0u;
        tg_reset(&m_tg);
    }
    if (m_tg_runs < GESTURE_WARMUP_RUNS)
    {
        m_tg_runs++;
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

    if (tg_update(&m_tg, (uint8_t) prob) == TG_TAP)
    {
        m_tap_count++;
    }
}

static void air_touch_click(void)
{
    air_touch_press_release_handler(true);
    air_touch_press_release_handler(false);
}

void test_air_touch_models(void)
{
    const uint8_t taps = m_tap_count;            /* single-byte reads are atomic on Cortex-M */

    if (p_gesture_ble_evt_handler == NULL)
    {
        m_tap_sent = taps;                       /* nobody listening: drop, don't replay later */
        return;
    }
    while (m_tap_sent != taps)                   /* one click per tap */
    {
        m_tap_sent++;
        air_touch_click();
    }
}
