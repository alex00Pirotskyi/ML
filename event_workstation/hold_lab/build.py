"""Make a pinned V5 comparator and two experimental variants.

The unchanged V5 header is the control. Debug instrumentation is compiled out
unless LP_CAPTURE is defined. This is separate from the workstation exporter.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).parent
REFERENCE = HERE.parent / "reference" / "LP_ACTIVITY.h"
V5_SHA = "c3d845f947c9966400fd21cc8c9ef832a5062af27f0bc4b00714d3706db6ef33"


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError("Unexpected V5 code at " + old[:60])
    return source.replace(old, new)


VARIANTS = ("V5", "H1", "H2")


def build(variant):
    if variant not in VARIANTS:
        raise ValueError("Unknown experiment")
    raw = REFERENCE.read_bytes()
    if sha256(raw).hexdigest() != V5_SHA:
        raise ValueError("This experiment is pinned to the original V5 reference")
    source = raw.decode()
    if variant == "H1":
        source = replace_once(source, """        /* Two seconds of sustained evidence at ~46 Hz. The first falling
         * frame still updates the live envelopes and unlocks the floor. */
        if (!q->active || rise <= 3.f) q->held = 0;
        else if (q->held < 92) ++q->held;""", """        /* H1: after the usual 92-frame entry, build up to 12 frames
         * of protection against intermittent dips. This counter gates only
         * the resting histogram and anchor. Never delay a score or release. */
        if (q->active && rise > 3.f) {
            if (q->held < 104) ++q->held;
        } else if (q->held > 92) --q->held;
        else q->held = 0;""")
    if variant == "H2":
        source = replace_once(source, "latched, active, held;",
                              "latched, active, held, resume;\n    float prior_db;")
        source = replace_once(source, "    int fault = clipped", """    /* H2: Remember the level of an established hold briefly. If the
     * same level returns, protect the floor again. Score the dip and
     * admit its quiet frames normally. Never bridge a hard fault. */
    if (q->held >= 92) {
        q->prior_db = h->slow;
        q->resume = 12;
    } else if (q->resume) {
        --q->resume;
        if (db > h->anchor + 5.f && lp_activity_abs(db - q->prior_db) < 3.f) {
            if (jump <= 14.f && db > h->last) step = 0;
            q->held = 92;
        }
    }
    int fault = clipped""")
        source = replace_once(source, "        q->blocked = 46;",
                              "        q->resume = 0;\n        q->blocked = 46;")
        source = replace_once(source, "                state->contact[channel].filtered = 0.f;",
                              "                state->contact[channel].resume = 0;\n"
                              "                state->contact[channel].filtered = 0.f;")
    source = replace_once(source, "#define LP_ACTIVITY_RUNTIME_VERSION 5", '''#define LP_ACTIVITY_RUNTIME_VERSION 5
#define LP_ACTIVITY_FLOOR_EXPERIMENT %d
#ifdef LP_CAPTURE
/* Debug only. Single stream and translation unit. Read after a fresh frame.
 * flags: 1 warmup, 2 clipped, 4 silent, 8 step, 16 noise, 32 channel
 * blocked, 64 band muted, 128 bad fit. Base -1 means no prediction. */
typedef struct {
    float db, floor_db, anchor, rise, base, filtered, output;
    uint8_t flags, frozen, active, held, blocked, latched, percent;
} lp_capture_channel_t;
static lp_capture_channel_t lp_capture[3];
#endif''' % VARIANTS.index(variant))
    source = replace_once(source, "    if (fault) q->latched = 1;", """#ifdef LP_CAPTURE
    lp_capture[c].flags = (clipped ? 2u : 0u) | (q->level < -22.f ? 4u : 0u) |
        (step ? 8u : 0u) | (q->level > 6.f && q->noise > .65f ? 16u : 0u) |
        (q->fit_bad ? 128u : 0u);
    lp_capture[c].db = db;
    lp_capture[c].frozen = q->held >= 92;
#endif
    if (fault) q->latched = 1;""")
    source = replace_once(source, "        if (lost >= 2 || state->contact[channel].blocked", """#ifdef LP_CAPTURE
        lp_capture_channel_t *trace = &lp_capture[channel];
        const lp_activity_contact_t *q = &state->contact[channel];
        const lp_psd_channel_t *h = &state->channel[channel];
        trace->flags |= (h->count < 46 ? 1u : 0u) | (q->blocked ? 32u : 0u) |
                        (lost >= 2 ? 64u : 0u);
        trace->blocked = q->blocked;
        trace->latched = q->latched;
        trace->floor_db = h->last - context[channel][0];
        trace->anchor = h->anchor;
        trace->rise = rise[channel];
        trace->base = -1.f;
        trace->filtered = trace->output = 0.f;
        trace->active = trace->held = trace->percent = 0;
#endif
        if (lost >= 2 || state->contact[channel].blocked""")
    source = replace_once(source, "        out[channel] = lp_activity_level(", """#ifdef LP_CAPTURE
        trace->base = out[channel];
#endif
        out[channel] = lp_activity_level(""")
    marker = "                                         rise[channel], median_rise, median_db, lost);"
    source = replace_once(source, marker, marker + """
#ifdef LP_CAPTURE
        trace->filtered = q->filtered;
        trace->active = q->active;
        trace->held = q->held;
        trace->output = out[channel];
        trace->percent = (uint8_t)(out[channel] * 100.f);
#endif""")
    return source.encode()


def export(folder):
    paths = {}
    for variant in VARIANTS:
        target = Path(folder) / variant
        target.mkdir(parents=True, exist_ok=True)
        path = target / "LP_ACTIVITY.h"
        path.write_bytes(build(variant))
        digest = sha256(path.read_bytes()).hexdigest()
        (target / "lp_capture_id.h").write_text('#define LP_CAPTURE_HEADER_SHA256 "' + digest + '"\n')
        paths[variant] = digest
    (Path(folder) / "headers.json").write_text(json.dumps(paths, indent=2) + "\n")
    return paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    print(export(parser.parse_args().output))
