#include "lp_capture.h"

/* Host-only adapter. One output record per electrode per submitted frame. */
void probe(unsigned n, const uint16_t *raw, const uint32_t *ids, float *out)
{
    t_core core = {0};
    lp_capture_start();
    for (unsigned i = 0; i < n; ++i) {
        for (unsigned c = 0; c < 3; ++c)
            for (unsigned z = 0; z < 5; ++z) core.emg_psd[0][c][z] = *raw++;
        const float *actual = lp_capture_tick(&core, i, ids[i], 0);
        for (unsigned c = 0; c < 3; ++c) {
            const lp_capture_channel_t *q = &lp_capture[c];
            *out++ = q->db;
            *out++ = q->floor_db;
            *out++ = q->anchor;
            *out++ = q->rise;
            *out++ = q->base;
            *out++ = q->filtered;
            *out++ = actual[c];
            *out++ = q->percent;
            *out++ = q->flags;
            *out++ = q->frozen;
            *out++ = q->active;
            *out++ = q->held;
            *out++ = q->blocked;
            *out++ = q->latched;
            *out++ = lp_stream.scored;
            *out++ = lp_stream.changed;
        }
    }
}
