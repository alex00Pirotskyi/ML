# Standalone muscle activity · V9

**Hold deployment.** Use this candidate to collect evidence. It won on development wearers, but the existing-feature control detected more weak proposals overall on the historical holdout. The evidence for an improvement is limited to some metrics, including isolated weak proposals and sustained coverage. No verified minimum contraction or paired refit loss can be stated.

## Train and inspect

From the ML repository root on Linux with Python 3.12 and a host C compiler, run

```bash
python -m pip install -r event_workstation/requirements.txt
python -m event_workstation --host 0.0.0.0 --no-auth
```

Open [Muscle activity](http://127.0.0.1:8765/muscle-activity) using the server address. The bundled run is available immediately. **Rebuild & train V9** scans the archives, freezes labels and review clips, and runs the comparison. **Rebuild labels** alone enables blind review. **Train V9 from snapshot** freezes the current journal and trains from saved labels. Rebuilding identical source data preserves the journal. V9 is the workstation default. V7 and V8 remain under **Older versions**, with separate runs and exports.

For a separate CLI reproduction with a fresh journal, use

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m event_workstation.activity_v9.pipeline /tmp/mudra-v9 run
python -m pytest -q event_workstation/tests/test_activity_v9.py
```

Use a complete checkout including the five archive roots listed in [data.py](data.py). The reference used Python 3.12, NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.3 and scikit-learn 1.8.0. The seed is 9091. Install Clang with ARM support, LLD and GNU size for the linked check. Missing ARM tools leave the size unverified. The reference and workstation rerun produced byte-identical headers.

## Data and review

The [manifest](reference/manifest.json) identifies 3,206 recordings from 59 wearer groups and 1,885,730 estimated spectra. We checked 9,119 files. We removed 2,449 copies by content and 3,193 by wearer and session, plus 269 constant streams, one invalid clock and one unknown wearer. The pipeline checks overlapping windows and excludes the specified faulty device wherever identifiable. These historical recordings lack device IDs and spectrum counters. Device exclusion cannot be guaranteed for unidentified files. The fallback counts changed spectra and suppresses duplicate updates per electrode. Separate equal spectra may collapse.

The bundled manifest uses unique 128-bit prefixes of content hashes, anonymized wearer indices and ordered frame counts. The local run also stores paths, full hashes, session metadata, the frozen journal and uncompressed per-frame arrays. The [644-clip queue](reference/queue.json) was sampled before fitting. The [journal](reference/reviews.json) starts empty. The review screen hides scores, proposals, reasons, split and other reviewers' first decisions. Compare each electrode to nearby quiet spectra, including weak isolated bursts, fades, relaxed motion and recovery. Label individual intervals, use uncertainty bounds and flag clearly faint ACTIVE examples. A gesture cue alone cannot establish contraction. Mark ambiguous cases UNCERTAIN. Use ARTIFACT for verified interference alone with a reason. Low confidence, conflicts and uncertain boundaries stay masked. Reviewed artifacts on training wearers count as hard negatives. Automatic quality protocols are separate stress probes.

The offline proposals use local stable windows, robust per-band spread and excursions over nearby quiet levels. They can see future observations within the same recording. The model cannot. The audit found 430,573 of 794,995 proposed active development frames below 3.5 dB received zero from the old rule. On historical wearers this was 79,549 of 142,629. The rise here uses the proposal reference, which differs from the old floor. **Zero independently confirmed false negatives can be counted yet.** The disagreement motivates review. No previous output supplies a training target.

Wearer aliases, both hands and repeat sessions share a fold. Four development folds supply out-of-fold predictions. Historical fold zero was available to past studies and stayed outside this selection. When each development fold has at least four reviewed events and one electrode-second of adjacent reviewed quiet, selection uses reviewed intervals, including faint flags alongside the frozen low-signal definition. The report also separates reviewed results when available. Counts, exposure and uncertainty still govern interpretation. Sparse reviews cannot establish generalization.

## Comparison

See the [protocol](PROTOCOL.md), [selection](reference/selection.json), [all 101 cutoffs](reference/curves.json) and [full report](reference/report.json). Scores are truncated after float32 multiplication by 100. All listed cutoffs are offline diagnostics only. The selected classifier uses eight local features with the same weights for all channels. One correction added longer histogram references to that single classifier and lost on development. No further tuning followed.

The table uses the 3% development quiet-time budget. Each column compares the same frames across candidates. Sensitivity is the mean of per-wearer hit fractions for the weakest proposed electrode events. The historical set contains 12 wearers, 10 with weak proposals. Reviewers have yet to verify any activity or quiet intervals.

| Inputs | Dev weak | Historical weak | Historical isolated weak, pooled | Sustained time covered | Quiet time high | Episodes / electrode-min |
|---|---:|---:|---:|---:|---:|---:|
| Existing causal inputs | 19.50% | 27.00% | 11.66% | 60.96% | 0.91% | 7.21 |
| **Normalized bands** | **20.84%** | **24.13%** | **16.47%** | **63.18%** | **0.79%** | **6.07** |
| Local dynamics | 20.30% | 23.53% | 13.44% | 52.22% | 1.20% | 10.62 |
| Dynamics + training perturbations | 20.73% | 24.47% | 15.09% | 53.57% | 1.35% | 12.14 |
| Two local references | 16.19% | 22.39% | 8.30% | 56.73% | 0.65% | 5.12 |

A hit requires the labeled electrode to reach the cutoff during the interval. The primary metric allows ongoing activity. The report separately counts new crossings. The weakest group has median four-band rise at or below 1.7064 local noise units, the development lower quartile. Quiet exposure comes from presumed relaxed CONNECTED and NOTHING protocols after the first second. Noisy movement can include genuine activation. Episodes count contiguous high runs within this exposure. Gaps over 60 ms split intervals. Invalid predictions count as misses and their time is also disclosed. Quiet occupancy uses all eligible exposure, including abstentions. The 5.27 historical quiet electrode-minutes include 20.96 unavailable seconds. The intervals below resample wearers 1,000 times and exclude label uncertainty.

| Dev budget | Cutoff | Historical weak macro, 95% interval | Hits / 8,281 | Quiet time high | Episodes / electrode-min |
|---|---:|---|---:|---:|---:|
| 1% | 70 | 16.11% (6.88–28.87%) | 1,255 | 0.20% | 1.33 |
| 3% | 63 | 24.13% (12.76–38.36%) | 1,988 | 0.79% | 6.07 |
| 5% | 59 | 31.25% (19.15–44.52%) | 2,592 | 1.97% | 12.52 |

At 63, 384 weak events were entirely unavailable. Only 514 had a new crossing. The worst supported wearer had 0/30 hits. Across all 29,670 proposed events, 14,196 were missed. One-frame events scored 346/1,629. Sustained intervals of at least 500 ms scored 5,008/5,719, with a p90 longest gap of 666 ms. The longest overall miss was 5,967 ms. Median and p90 first-response times among hits were 18 and 150 ms. The first below-cutoff sample after an observed end took 0 and 18 ms, with 4,879 censored hits. This describes the evidence signal alone. Mid and strong protocol proposals scored 483/861 and 476/862. Fragmented proposals cannot establish actual hold performance.

### How faint and how portable?

Valid historical quiet scores had 10th, 50th and 90th percentiles of 35, 42 and 52. For weak active frames they were 42, 55 and 79. At cutoff 63, only 570/9,105 events peaking below 3.5 dB responded. At 4–6 local noise units the mean event hit rate was 84.5%, reaching 91.5% at 8 or above (2,433 events, eight wearers). None of the reported bins establishes 95% sensitivity. These are relative recording statistics. They cannot establish force, microvolts or a reliable physical detection limit.

An auxiliary refit excluded reverse hand orientation from training for 31 known wearers. Weak sensitivity was 20.44% with 4.58% quiet occupancy at 63. The diagnostic reused development cutoffs, which had seen those orientations. No paired position or strap tension labels exist. The two field runs contain scores and cues alone. The CH3 soft median fell from 76 to 34 while CH2 moved from 39.5 to 38. They cannot distinguish loss of signal from baseline absorption or output compression.

The training folds supply perturbation bounds. Final bounds for gain, band variation, noise and drift were 4.60, 0.90, 1.37 and 0.92 dB. A simulated constant gain left weak sensitivity near 24.1%. A sudden positive shift raised quiet occupancy to 40.9%. A negative shift reduced weak sensitivity to 20.2%. In 18 synthetic startup sequences from quiet recordings, a sustained 4.60 dB increase after warmup stayed high on 77.4% of evaluated samples. Starting with that increase already present reduced the response to about 1%. These are engineering tests only. A real refit loss is unknown.

For a paired test, randomize normal, shifted, looser and tighter usable fits within each wearer. Repeat the same brief and sustained faint contractions in each position. Capture relaxed references, passive movement, active motion, raw 3 × 5 spectra, clock, frame counter, device, model hash and independent electrode annotations. Preserve sessions for paired comparisons before retraining.

## Embedded candidate

Use only [LP_ACTIVITY.h](reference/LP_ACTIVITY.h) for V9 in the inference translation unit. Keep the existing V7 header for rollback. The [weights](reference/model.json) and [report](reference/report.json) identify the snapshot, feature and teacher versions. V9 uses raw PSD codes before mean subtraction. Its output is uncalibrated local evidence in [0, 1]. **Do not reuse old cutoffs.** A cutoff of 25 gives 93.76% active time on the development quiet proxy.

```c
#include "LP_ACTIVITY.h"

/* Once at startup, after a refit, reconnect or a gap over 150 ms */
lp_activity_reset();

/* On each update, in the same translation unit */
float local[LP_ACTIVITY_NUM_OUTPUTS];
lp_activity_predict_probabilities(&m_feat_core, local);
```

For validity bits call `lp_activity_v9_update(&m_feat_core, counted, local)` instead. Use 1 only once per hardware-confirmed fresh spectrum. Use 0 for per-electrode change detection. Relax for the first 32 fresh spectra per channel. A cleared bit means warmup or invalid input, represented as zero. Each channel maintains its own center, spread, dynamics and cached score. A bounded reference update freezes during elevation and adapts faster downward. There is no score filter, voting, partner requirement or gesture logic.

The [archived stage trace](../activity_v8/reference/stages.json) showed 679/76,662 mid-protocol rows at 39–40 in the V7 base output, 10,527 after pair support and 10,522 at output. Disabling support left 593. V9 removes this path. Natural 39–40 scores remain possible. The V9 report traces codes, features, linear margin, Python and C scores and integer conversion. It includes scores of 39–40 on 1,820 of 13,731 valid historical quiet samples.

Independent NumPy and the streaming C export matched all 306,123 historical spectra exactly, including integer conversion. Reset, duplicates, permutations and replacing each pair of neighbors passed. Clang 19.1.7 with Cortex-M4F hard float, -Os and FP contraction off linked 2,024 of 20,480 bytes, with 1,740 bytes static RAM and a conservative 296-byte stack bound. Host replay averaged about 0.37 µs per triplet including harness overhead. Target timing remains unmeasured. Measure cycle counts on the actual board including the 32nd-frame median sort, regular fresh frames, repeats and resets before deployment.
