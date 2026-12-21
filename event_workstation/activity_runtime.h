/* Streaming-only contact and level processing. All PSD values are log codes.
 * The feature-array interface returns just the base regression, without state. */
#define LP_ACTIVITY_RUNTIME_VERSION 7

static inline float lp_activity_abs(float x) { return x < 0.f ? -x : x; }

/* Channel-local fault latch. The running baseline must never learn an open
 * electrode. Re-enable only after consecutive plausible near-rest spectra. */
static inline void lp_activity_contact_step(
    lp_activity_state_t *state, unsigned c, const uint16_t raw[5], const float *fit)
{
    lp_activity_contact_t *q = &state->contact[c];
    lp_psd_channel_t *h = &state->channel[c];
    float v[5];
    int clipped = 0;
    for (unsigned z = 0; z < 5; ++z) {
        v[z] = lp_psd_db(raw[z]);
        clipped |= raw[z] == 65535u;
    }
    const float db = ((v[1] + v[4]) + 2.f * (v[2] + v[3])) / 6.f;
    const float jump = q->seen ? lp_activity_abs(db - q->previous_db) : 0.f;
    const float alpha = q->seen ? .10f : 1.f;
    float low_delta = q->seen ? lp_activity_abs(v[0] - q->previous_low) : 0.f;
    q->previous_low = v[0];
    q->seen = 1;
    q->previous_db = db;
    q->level += alpha * (db - q->level);
    q->variation += alpha * (low_delta - q->variation);
    q->low += alpha * (v[0] - db - q->low);
    q->middle += alpha * (v[2] - db - q->middle);

    /* Narrow, unusually stable low-band energy or weak middle-band power.
     * A high absolute level by itself is insufficient to reject a squeeze. */
    int shape = (q->variation < .45f && q->low > -1.5f) ||
                (q->variation < .85f && q->middle < -2.f);
    q->noise += .25f * ((float)shape - q->noise);
    if (fit && !(fit[c] > .20f && fit[c] <= 1.f)) {
        if (q->fit_bad < 3) ++q->fit_bad;
    } else q->fit_bad = 0;

    /* A quick release can land back at the known resting floor. */
    int step = h->count >= 12 && jump > 11.f &&
               (jump > 14.f || lp_activity_abs(db - h->anchor) > 5.f);
    /* Permit a short return to the same sustained level after a dip.
     * This only exempts a moderate upward jump. Clipping, silence, noise,
     * large steps and the optional compatibility veto still apply. */
    if (q->held >= LP_PSD_LOCK_FRAMES && jump <= 14.f && db > h->last &&
        h->last < h->anchor + 5.f && lp_activity_abs(db - q->plateau) < 2.5f)
        step = 0;
    int fault = clipped || q->level < -22.f || step || q->fit_bad >= 3;
    if (fault) q->latched = 1;
    if (fault || (q->level > 6.f && q->noise > .65f)) {
        q->blocked = 46;
        q->recovery = 0;
    } else if (q->blocked) {
        int quiet = db > -22.f && db < 7.f &&
                    (h->count < 12 || lp_activity_abs(db - h->anchor) < 5.f);
        if (!quiet || (fit && !(fit[c] >= .55f && fit[c] <= 1.f))) q->recovery = 0;
        else if (++q->recovery >= 10) q->latched = 0;
        if (q->blocked > 1 || !q->latched) --q->blocked;
        if (!q->blocked) {
            q->recovery = 0;
            h->last = h->older = h->slow = h->fast = db;
            for (unsigned z = 0; z < 4; ++z) h->zone[z] = v[z+1];
        }
    }
}

static inline float lp_activity_median(float a, float b, float c)
{
    lp_psd_order(&a, &b);
    lp_psd_order(&b, &c);
    lp_psd_order(&a, &b);
    return b;
}

/* A fast return to baseline must end a response even while the slow
 * envelope is high. Both rises use the same causal anchor. */
static inline float lp_activity_rise(const float f[LP_PSD_COUNT])
{
    float slow = f[5] + f[10] - f[0];
    return f[11] < slow ? f[11] : slow;
}

/* Use the other electrodes only to adjust the size of a local response.
 * The absolute power term has at most 1.6 dB of influence. Limit the full
 * adjustment so that a strong local contraction remains visible. */
static inline float lp_activity_adjust(float rise, float median_rise, float median_db)
{
    float shared = rise + .5f * (median_rise - rise);
    float diff = median_db + 14.f - shared;
    if (diff < -4.f) diff = -4.f;
    if (diff > 4.f) diff = 4.f;
    float adjusted = shared + .4f * diff;
    /* For a strong local contraction, quiet neighbors can trim at most
     * 1 dB instead of 4. Preserve the old calibration near rest. */
    float strong = (rise - 5.f) * .6f;
    if (strong < 0.f) strong = 0.f;
    if (strong > 3.f) strong = 3.f;
    if (adjusted < rise - 4.f + strong) return rise - 4.f + strong;
    if (adjusted > rise + 2.f) return rise + 2.f;
    return adjusted;
}

static inline float lp_activity_level(lp_activity_contact_t *q, int fresh, float score,
                                      float rise, float median_rise, float median_db, int lost,
                                      const float f[LP_PSD_COUNT])
{
    const float slow = f[5] + f[10] - f[0];
    if (fresh) {
        /* Distinguish a brief fluctuation from a confirmed return toward
         * the resting floor. Both the raw and median levels must fall. */
        if (f[11] < 6.f && f[10] < 6.f && slow - f[11] > 3.5f) {
            if (q->falling < 2) ++q->falling;
        } else q->falling = 0;
        float rate = .5f;
        if (score < q->filtered) {
            if (q->falling >= 2) rate = 1.f;
            else if (q->active && f[11] > 2.f) rate = .35f;
        }
        q->filtered += rate * (score - q->filtered);
        if (q->falling >= 2 && q->filtered < .15f) q->filtered = 0.f;
        q->active = q->filtered >= .15f || (q->active && q->filtered > .06f);
        /* Four extra frames protect only the baseline after a stable hold.
         * The live estimate and release continue updating on every frame. */
        if (q->active && rise > 3.f) {
            if (q->held < LP_PSD_LOCK_FRAMES + 4u) ++q->held;
            if (q->held == LP_PSD_LOCK_FRAMES ||
                (q->held > LP_PSD_LOCK_FRAMES && f[10] > 4.f)) q->plateau = q->level;
        } else if (q->held > LP_PSD_LOCK_FRAMES) --q->held;
        else q->held = 0;
    }
    score = q->filtered;
    /* Support a stable local response only after activation. Never amplify
     * the declining tail using the slow envelope alone. */
    if (!lost && q->active && q->held >= 12 && rise > 2.5f && f[11] + 1.f > slow) {
        float local = .15f + (rise - 4.5f) * .06f;
        if (local > .22f) local = .22f;
        if (local > score) score = local;
    }
    if (!q->active || rise <= 3.f || (lost && score < .15f)) return score;
    float u = lost ? rise : lp_activity_adjust(rise, median_rise, median_db);
    float level;
    if (u < 4.f) level = .15f + (u - 4.f) * .07f;
    else if (u < 7.f) level = .15f + (u - 4.f) * (.23f / 3.f);
    else if (u < 11.f) level = .38f + (u - 7.f) * (.40f / 4.f);
    else if (u < 15.f) level = .78f + (u - 11.f) * (.13f / 4.f);
    else if (u < 24.f) level = .91f + (u - 15.f) * (.09f / 9.f);
    else level = 1.f;
    if (level <= score) return score;
    float alpha = rise >= 5.f ? 1.f : (rise - 3.f) * .5f;
    if (score < .15f) alpha *= (score - .06f) / .09f;
    return score + alpha * (level - score);
}

/* A weaker electrode can track a real contraction without reaching the
 * scalar model's activation threshold. Require its own rise and a partner.
 * Use the uncapped dB envelopes to recognize a decline even at saturation. */
static inline void lp_activity_pair_step(lp_activity_state_t *state, int fresh,
                                         unsigned valid, float out[3])
{
    float level[3] = {0}, drop[3] = {0}, strongest = 0.f;
    for (unsigned c = 0; c < 3; ++c) {
        if (!(valid & (1u << c))) continue;
        const float *f = state->cache[c];
        const float fast = f[4] + f[10] - f[0];
        drop[c] = f[5] - f[4];
        level[c] = fast + .35f * drop[c];
        if (fast > strongest) strongest = fast;
    }
    const float pair = lp_activity_median(level[0], level[1], level[2]);
    const float fall = lp_activity_median(drop[0], drop[1], drop[2]);
    for (unsigned c = 0; c < 3; ++c) {
        lp_activity_contact_t *q = &state->contact[c];
        if (!(valid & (1u << c))) {
            if (fresh) {
                q->support = 0.f;
                q->decline = 0;
            }
            continue;
        }
        if (fresh) {
            const float local = level[c] < pair ? level[c] : pair;
            float target = (local - 2.f) * .14f;
            if (target > .40f) target = .40f;
            /* Bound the correction by the weaker local prediction. When
             * both begin falling, stop replenishing support immediately. */
            if (target > 6.f * q->filtered) target = 6.f * q->filtered;
            if (target < 0.f || strongest < 8.f ||
                (drop[c] > 1.f && fall > .5f)) target = 0.f;
            q->support += (target > q->support ? .8f : .26f) * (target - q->support);
            if (fall > 1.25f && drop[c] > .75f) {
                if (q->decline < 2) ++q->decline;
            } else q->decline = 0;
        }
        if (out[c] < q->support) out[c] = q->support;
        /* Never accelerate on a single fresh observation or on one weak
         * channel alone. Leave a stable or rising electrode unchanged. */
        if (q->decline >= 2 && fall > 2.5f && drop[c] > 1.f) {
            const float factor = 1.f - (fall - 2.5f) * .65f;
            /* Easing a strong contraction can also cause a large drop.
             * Retain progressively more of a still-elevated signal. */
            float retained = (level[c] - 9.f) * .1f;
            if (retained > 1.f) retained = 1.f;
            if (retained < 0.f) retained = 0.f;
            out[c] *= factor > retained ? factor : retained;
        }
    }
}
