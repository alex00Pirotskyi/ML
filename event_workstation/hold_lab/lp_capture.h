#ifndef LP_CAPTURE_H
#define LP_CAPTURE_H
/* Optional single-stream logger for the study builds from build.py.
 * Include first, in the one translation unit owning prediction. The caller
 * supplies IDs from the acquisition task, not BLE or a floating-point clock. */
#include <stdint.h>
#define LP_CAPTURE 1
#include "LP_ACTIVITY.h"
#include "lp_capture_id.h"
#ifndef LP_CAPTURE_CLOCK
#define LP_CAPTURE_CLOCK() 0u     /* optionally map to a running cycle counter */
#endif

typedef struct {
    uint32_t update, spectrum, device_us, scored, changed, cycles;
    uint8_t initialized, new_spectrum, changed_codes;
    float out[3];
} lp_capture_stream_t;

static lp_capture_stream_t lp_stream;

static inline void lp_capture_start(void)
{
    lp_activity_reset();
    lp_stream = (lp_capture_stream_t){0};
}

/* Update once each control tick with a coherent snapshot of the latest
 * available spectrum. Never invoke an additional predictor for debugging.
 * lp_capture[] is valid for changed_codes rows only. */
static inline const float *lp_capture_tick(const t_core *core, uint32_t update,
                                          uint32_t spectrum, uint32_t device_us)
{
    lp_stream.update = update;
    lp_stream.device_us = device_us;
    lp_stream.new_spectrum = !lp_stream.initialized || spectrum != lp_stream.spectrum;
    lp_stream.changed_codes = 0;
    lp_stream.cycles = 0;
    if (!lp_stream.new_spectrum) return lp_stream.out;
    int changed = !lp_stream.initialized;
    for (unsigned c = 0; c < 3; ++c)
        for (unsigned z = 0; z < 5; ++z)
            changed |= lp_activity_default_state.previous[c][z] != core->emg_psd[0][c][z];
    lp_stream.spectrum = spectrum;
    lp_stream.initialized = 1;
    lp_stream.changed_codes = (uint8_t)changed;
    lp_stream.changed += (uint32_t)changed;
    ++lp_stream.scored;
    const uint32_t start = LP_CAPTURE_CLOCK();
    lp_activity_predict_probabilities(core, lp_stream.out);
    lp_stream.cycles = (uint32_t)LP_CAPTURE_CLOCK() - start;
    return lp_stream.out;
}
#endif
