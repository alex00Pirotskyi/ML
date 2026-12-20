/* Streaming-only contact and level processing. All PSD values are log codes.
 * The feature-array interface returns just the base regression, without state. */
#define LP_ACTIVITY_RUNTIME_VERSION 4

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

    int fault = clipped || q->level < -22.f || (h->count >= 12 && jump > 11.f) ||
                q->fit_bad >= 3;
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

/* A short peak keeps its original score. A maintained rise also uses the
 * slower envelope, with a continuous fade-in above the activity threshold. */
static inline float lp_activity_level(float score, const float f[LP_PSD_COUNT])
{
    if (score <= .15f) return score;
    float rise = f[5] + f[10] - f[0]; /* slow dB relative to the anchored floor */
    if (f[11] < rise) rise = f[11];   /* stop on release */
    if (rise <= 6.25f) return score;
    float level;
    if (rise < 9.f) level = .15f + (rise - 6.25f) * (.25f / 2.75f);
    else if (rise < 12.f) level = .40f + (rise - 9.f) * (.35f / 3.f);
    else if (rise < 16.f) level = .75f + (rise - 12.f) * (.18f / 4.f);
    else if (rise < 21.f) level = .93f + (rise - 16.f) * (.07f / 5.f);
    else level = 1.f;
    if (level <= score) return score;
    return score >= .30f ? level : score + (level - score) * ((score - .15f) / .15f);
}
