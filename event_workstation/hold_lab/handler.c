/* Diagnostic harness. Compile against the original six-argument V3 file. */
#include "pressure_release_v3.h"
#include <string.h>

/* Return the first request for button-up. Use -1 for a right-censored trial.
 * st stores the reference (one-based), age, consecutive clear, weak and
 * below-hold counts, followed by the release reason. */
int trace_release(const int8_t *x, int n, int trigger, int32_t (*st)[6])
{
    int8_t h[4][LP_WINDOW] = {{0}};
    pressure_release_model_reset();
    for (int i = 0; i < n; ++i) {
        for (int c = 0; c < 4; ++c) {
            memmove(h[c]+1, h[c], LP_WINDOW-1);
            h[c][0] = x[4*i+c];
        }
        const bool up = pressure_release_handler_model(h[0], h[1], h[2], h[3],
                                                      LP_WINDOW, i >= trigger);
        const pressure_release_model_state_t *q = &lp_release;
        st[i][0] = (q->age < LP_GUARD || (up && q->age == LP_GUARD)) ? 0 : q->ref + 1;
        st[i][1] = q->age;
        st[i][2] = q->clear;
        st[i][3] = q->weak;
        st[i][4] = q->below_hold;
        if (up) {
            st[i][5] = q->age == LP_GUARD ? 1 : q->clear >= LP_RELEASE_COUNT ? 2 :
                       q->weak >= LP_WEAK_COUNT ? 3 : q->below_hold >= LP_NO_HOLD_COUNT ? 4 :
                       q->age >= LP_MAX_UPDATES ? 5 : 6;
            return i;
        }
    }
    return -1;
}
