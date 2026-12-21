# Long hold experiments and diagnostic capture

Keep the current V5 reference for deployment. H1 and H2 are experimental. Neither passed the release comparison. This package changes no workstation default, production header, tree, TAP decision or release threshold.

## What the experiments isolate

V5 waits for 92 consecutive fresh spectra of local evidence before freezing its resting histogram. A dip can clear the counter. On a 60 s synthetic single-channel plateau, we lowered the power to baseline for two frames every 90 frames after the first five seconds. At +10 dB the V5 floor rose by 9.5 dB, and the median score fell from 0.334 to 0.040. At +12 dB the upward step after a dip instead tripped the jump check and the signal remained blocked. These are separate reproducible mechanisms. They cannot establish the cause of a score-only trace.

- **H1** gives an established hold up to 12 fresh frames of protection against short dips. It keeps updating the live score. It fixes the +10 dB example but leaves the +12 dB fault.
- **H2** remembers the previous elevated level briefly. While low it accepts quiet observations. When power returns close to the prior slow envelope it can restore the lock and exempt an upward jump of at most 14 dB. Clipping, silence and noise checks remain. A return after a real contact change could be mistaken for recovery. Test on a bench only.

## Reproduce

Use Linux with a C compiler, the workstation requirements and the original V5 checkout. The source header is pinned by SHA-256. The handler must match the six-argument V3 in the original evidence folder. The score files and handler are external inputs. Run from the repository root, with EVIDENCE set to the extracted directory.

```bash
python -m event_workstation.hold_lab.build /tmp/holds/headers
python -m event_workstation.hold_lab.evidence "$EVIDENCE" /tmp/holds
python -m event_workstation.hold_lab.compare "$EVIDENCE/pressure_release_v3.h" /tmp/holds
python -m event_workstation.hold_lab.stress /tmp/holds/stress
python -m event_workstation.hold_lab.measure /tmp/holds/size.json
python -m pytest -q event_workstation/tests/test_hold_lab.py
```

The size test needs Clang with a Cortex-M4 backend and size or llvm-size. Its timing is a median over 15 host runs including unpacking and reset. For physical latency use the device cycle hook below. Size excludes the existing core, release handler, debug transport and application.

## Interpreting event replay

- **Recorded scores** use the second consecutive TAP ≥17/20 as an inferred start. Run the original V3 once per logged row and stop at its first release. The firmware flag and sequence numbers are absent. The trace contains one-based reference electrode, counters and reason codes (0 tracking or idle, 1 guard, 2 clear, 3 weak, 4 below hold, 5 timeout, 6 invalid, −1 after release). Without a tap pair the event appears only in the review table.
- **Repository spectra** use each complete deduplicated recording. Both models and the control run continuously in C from the beginning of each file. Events use PointerState as a timing proxy. The model never sees that field. Start the external flag at the first 225 Hz tick at or after pointer down. Retain the latest available score with no lookahead and truncate each float times 100 to the firmware integer. This reconstructed clock cannot recover dropped frames. TAP scores are missing, so a valid zero fills the input checked only for range. This tests conditional release, never TAP initiation.
- Exclude events starting before 1.3 s, shorter than 400 ms or ending at the last observed row. Follow-up stops at the next pointer down or the last row. Event number is zero-based within session. Negative deltas indicate premature requests relative to the pointer. An unobserved release is right-censored. The median and p95 use observed nonnegative releases only. Each still-down fraction requires enough follow-up for its own denominator. Timeouts have a separate code. Group by session, orientation, participant alias, duration and effort. The files lack reliable device IDs and refit labels.
- **Fold 0** preserves the existing grouped split. The V5 comparison covers 54 mid, 48 strong and 49 soft events after exclusions. Only two participant groups contributed per effort. These recordings were inspected during development and contain no 20–60 s mid/strong holds. Comparing paired outcomes, none of 31 early mid/strong V5 requests became an observed post-pointer-up request with H1 or H2. For H2 one early request became unobserved, one previously censored trial gained a release, and the strong p95 moved from 612 to 623 ms. Brief quiet responses rose from 9/132 to 10/132. No promotion.

## Capture on a band

Use the generated **V5** directory first. Put its LP_ACTIVITY.h and lp_capture_id.h on the include path alongside lp_capture.h from this package. Include lp_capture.h before any activity header in one C file. Compare the build ID with the actual compiled file. Keep the three standard activity outputs and invoke only one predictor per spectrum. Use the five original log codes per electrode, before PSD mean normalization.

```c
/* Optional before the include, if the application enables a cycle counter
 * and has included its CMSIS device headers:
 * #define LP_CAPTURE_CLOCK() (DWT->CYCCNT)
 */
#include "lp_capture.h"

void on_stream_start(void) {
    lp_capture_start();
}

const float *on_control_tick(const t_core *core, uint32_t update_id,
                             uint32_t spectrum_id, uint32_t device_us) {
    return lp_capture_tick(core, update_id, spectrum_id, device_us);
}
```

Feed a coherent core snapshot from the first valid spectrum onward. Generate spectrum_id at acquisition. Keep it constant on intervening control updates. Reset on stream restart. Save at least 2 s relaxed before activity and 2 s after lift-off. Keep TAP as the only initiator and use FIT CHECK separately at relaxed fitting. The caller owns the transport and event labels. Copy the snapshot before the next update, never block prediction on logging.

- Save session metadata once, including LP_CAPTURE_HEADER_SHA256, LP_ACTIVITY_RUNTIME_VERSION, LP_ACTIVITY_FLOOR_EXPERIMENT, firmware commit, clock rate, PSD mean setting, anonymous wearer, band, fit and orientation.
- Each control tick, record update ID, acquisition spectrum ID, device time, three actual transmitted integers, TAP Q20, pressed flag, button events and synchronized physical contact or force. Record the cue separately. Log transport gaps and reset markers. Update ID and spectrum ID must have independent sources.
- On each new spectrum save all 15 raw codes, lp_stream.scored, changed, changed_codes and cycles. A zero cycle value with the default hook means unmeasured. A new ID with identical codes counts as a call while V5 history stays fixed. The cached output remains valid. The three lp_capture records describe the last changed spectrum. In each, db is current power, floor_db and anchor are the model baselines, rise is the local envelope, base is the regressor before filtering (−1 if skipped), filtered and output distinguish smoothing from level adjustment, and percent uses truncation. The difference between output and filtered gives the boost. Compare percent to the real transmitted byte.
- Flags use bits 1 warmup, 2 clipping, 4 silence, 8 step, 16 noise, 32 blocked channel, 64 whole-band suppression, 128 bad external fit. Frozen describes the incoming histogram lock. Blocked and latched distinguish signal rejection. History-derived values may be stale on blocked channels. Measure score changes before interpreting contact loss.
- Repeat matched medium and strong holds across both bands, orientations and refits. Include abrupt and gradual release, movement at lift-off, brief relaxation without separation, taps, no-contact contractions and rest. Separate training and test wearers, devices and sessions. Do not promote a candidate until independent physical-contact events show fewer early and stuck releases without a worse release tail or more quiet responses.
