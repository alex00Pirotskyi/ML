/* Optional passive trace for one trial. Include in one C file.
 * Cortex-M4 little endian. The sink must copy immediately and never wait.
 * Supply the exact build strings from capture.py identify. All callbacks
 * use the same microsecond clock since trial reset. Serialize producers.
 * A dropped record remains visible as a gap in the next sequence number. */
#ifndef LP_BENCH_CAPTURE_H
#define LP_BENCH_CAPTURE_H
#include <stdint.h>
#ifndef LP_BENCH_SINK
#error "Define LP_BENCH_SINK(ptr, bytes) to enqueue a copy of a complete record"
#endif

typedef struct {
    uint8_t tag, a, b, c;
    uint32_t seq, us;
} lp_bench_prefix;
typedef struct {
    uint32_t record, spectrum, prediction, update;
} lp_bench_state;

static inline lp_bench_prefix lp_bench_head(lp_bench_state *s, uint8_t tag, uint32_t us)
{
    const lp_bench_prefix h = {tag, 0, 0, 0, ++s->record, us};
    return h;
}

static inline void lp_bench_begin(lp_bench_state *s)
{
    const lp_bench_state empty = {0};
    *s = empty;
    const struct { lp_bench_prefix h; char identity[108]; } data =
        {lp_bench_head(s, 'B', 0), LP_BENCH_MODEL_SHA LP_BENCH_FW_SHA};
    LP_BENCH_SINK(&data, sizeof data);
}

/* A is the raw synchronized ADC triplet before FFT. I is raw accel + gyro. */
static inline void lp_bench_adc(lp_bench_state *s, uint32_t us, int32_t a, int32_t b, int32_t c)
{
    const struct { lp_bench_prefix h; int32_t adc[3]; } data =
        {lp_bench_head(s, 'A', us), {a, b, c}};
    LP_BENCH_SINK(&data, sizeof data);
}

static inline void lp_bench_imu(lp_bench_state *s, uint32_t us, const int16_t v[6])
{
    const struct { lp_bench_prefix h; int16_t imu[6]; } data =
        {lp_bench_head(s, 'I', us), {v[0],v[1],v[2],v[3],v[4],v[5]}};
    LP_BENCH_SINK(&data, sizeof data);
}

/* Initial contact and every independent switch transition. 2 = uncertain. */
static inline void lp_bench_contact(lp_bench_state *s, uint32_t us, uint8_t contact)
{
    lp_bench_prefix data = lp_bench_head(s, 'C', us);
    data.a = contact;
    LP_BENCH_SINK(&data, sizeof data);
}

/* Once at acquisition even if the raw codes happen to repeat.
 * Copy from the packed core to an aligned channel-major buffer first. */
static inline uint32_t lp_bench_spectrum(lp_bench_state *s, uint32_t us, const uint16_t raw[15])
{
    struct { lp_bench_prefix h; uint32_t id; uint16_t psd[16]; } data;
    data.h = lp_bench_head(s, 'S', us);
    data.id = ++s->spectrum;
    for (unsigned i = 0; i < 15; ++i) data.psd[i] = raw[i];
    data.psd[15] = 0;
    LP_BENCH_SINK(&data, sizeof data);
    return data.id;
}

/* Once per actual model invocation. Pass its input ID, never an IMU count. */
static inline uint32_t lp_bench_predicted(lp_bench_state *s, uint32_t us,
                                           uint32_t input_id, const float out[3])
{
    const struct { lp_bench_prefix h; uint32_t id, input; float score[3]; } data =
        {lp_bench_head(s, 'P', us), ++s->prediction, input_id, {out[0],out[1],out[2]}};
    LP_BENCH_SINK(&data, sizeof data);
    return data.id;
}

/* Once after every history/handler update including idle. The three
 * percentages must be the actual integers presented to the handler. */
static inline void lp_bench_update(lp_bench_state *s, uint32_t us,
    uint32_t prediction_id, int8_t ch1, int8_t ch2, int8_t ch3, int8_t tap_q20,
    uint8_t down_edge, uint8_t button_after, uint8_t up_reason)
{
    struct { lp_bench_prefix h; uint32_t tick, prediction; uint8_t tap, down, button, reason; } data =
        {lp_bench_head(s, 'T', us), ++s->update, prediction_id, (uint8_t)tap_q20,
         down_edge, button_after, up_reason};
    data.h.a = (uint8_t)ch1;
    data.h.b = (uint8_t)ch2;
    data.h.c = (uint8_t)ch3;
    LP_BENCH_SINK(&data, sizeof data);
}

static inline void lp_bench_end(lp_bench_state *s, uint32_t us)
{
    const lp_bench_prefix data = lp_bench_head(s, 'E', us);
    LP_BENCH_SINK(&data, sizeof data);
}
#endif
