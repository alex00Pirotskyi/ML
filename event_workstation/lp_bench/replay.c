/* Host harness for the unmodified, externally supplied V6 release handler. */
#include "pressure_release_v6.h"
#include <string.h>

int replay(int n, const int8_t rows[][4], int start, uint8_t counts[][4])
{
    int8_t h[4][LP_HISTORY] = {{0}};
    pressure_release_model_reset();
    for (int i = 0; i < n; ++i) {
        for (unsigned j = 0; j < 4; ++j) {
            memmove(h[j]+1, h[j], LP_HISTORY-1);
            h[j][0] = rows[i][j];
        }
        bool up = pressure_release_handler_model(h[0], h[1], h[2], h[3],
                                                LP_HISTORY, i >= start);
        counts[i][0] = lp_release.firm;
        counts[i][1] = lp_release.fast;
        counts[i][2] = lp_release.fade;
        counts[i][3] = pressure_release_model_last_reason();
        if (up) return i;
    }
    return -1;
}
