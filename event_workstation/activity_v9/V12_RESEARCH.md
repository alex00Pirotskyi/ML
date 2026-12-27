# V12 muscle activity regression

[Workstation](http://127.0.0.1:8765/muscle-activity/v12) · [Firmware header](v12_reference/LP_ACTIVITY.h) · [Trial history](v12_reference/trials.json) · [Selection](v12_reference/selection.json) · [Replay](v12_reference/report.json) · [Protocol](PROTOCOL.md#v12-hold-stability)

## Decision

Use V12 for steadier activity readings and keep the existing tap and release logic. The improvement is in the reported strength during a hold. V12 did not improve release speed, close gaps below 25 or resolve elevated readings while the wrist is bent. It is ready for on-band verification. Keep V11.1 as the rollback until that check passes.

Trial 3 won with the original label recipe. Of 400 trials, 303 used that recipe and 97 used the alternative. The best alternative reached 0.78352 loss. The control scored 0.77468, the winner scored 0.76823 and final calibration reached 0.76467 on the V12 objective. These figures rank candidates on this snapshot and are not accuracy percentages.

Refitting retained the same 64 features and 45 trees as V11.1. The two LightGBM files differ only in training thread count. V12 increases the weight of the existing local PSD rise mapping from 0.65 to 0.73. When both the previous and current reported levels reach 25, it smooths small changes more than large changes. The maximum weight on the prior reading is 0.78. The filter bypasses entry from below 25 and any current reading below 25. A change between two active strengths can take longer to settle.

## What the evidence supports

The output estimates local muscle activity in each of three electrodes. The requested effort bands are 0–24 relaxed, 25–49 soft, 50–74 mid and 75–100 strong. A strong cue is an instruction to the wearer. We have no load cell or independent measurement of effort, and the wearer may recruit one muscle more than another.

* [Hagengruber et al. (2022)](https://www.mdpi.com/1424-8220/22/4/1368) used EMG evidence relative to rest for proportional labels to reduce reaction-time error. Here, pointer markers delimit candidate holds, local evidence determines which targets can move and ambiguous edges stay out of the new refinement. This study used a different task and does not prescribe our thresholds.
* [Mogk and Keir (2003)](https://pubmed.ncbi.nlm.nih.gov/12775491/) measured forearm activity across combinations of forearm and wrist posture. Posture alone can change muscle loading. A bent wrist after finger release can therefore produce legitimate activity. Forcing all post-release targets to zero would confuse wrist activity with contact.
* [Smith et al. (2011)](https://pmc.ncbi.nlm.nih.gov/articles/PMC4241762/) examined the tradeoff between controller delay and classification accuracy. This motivated measuring release and transient failures separately from score smoothness. V12 applies no future samples in firmware.
* [Hwang, Hahne and Müller (2017)](https://doi.org/10.1371/journal.pone.0186318) tested real-time regression control during changes in arm position and after removing and reapplying electrodes. Offline performance did not fully predict online control. Refitting the band is part of the acceptance test below.

## Data and safeguards

The frozen [manifest](v12_reference/manifest.json) matches V11.1 across 3,206 recordings and 1,885,730 frames. The split uses the file checksum alone. Folds 1–4 rotate through validation. Fold 0 is the same historical benchmark used in earlier releases. Three mostly relaxed field traces stay outside the search. Files can share wearers, so this study cannot establish accuracy on an unseen wearer.

The two training recipes each sampled 54,400 electrode readings from 2,389 development files. Each recipe ran its own recursive feature elimination on the training side of every split. The [RFE report](v12_reference/rfe_report.json) retains both sets of rankings and sample hashes. The candidate set has 105 local PSD features including differences and all five PSD Lite features. There is no waveform length, IMU, FIT CHECK, tap, pointer input or cross-channel mixing in the model.

Development replay used 144 soft holds from 27 files, 197 mid from 36, 74 strong from 14, 149 drags, 314 swipes and 13 other presses. Relaxed exposure came from 28 quiet files. Each file counts equally within its group. We held the scoring labels, gesture windows and file split fixed across alternatives. Trial 1 reproduced the calibrated V11.1 validation metrics. We then scored every V12 trial with its deployed four-zone mapping, including the proposed smoothing and gate settings. The first eight trials are controlled comparisons. All 400 fit models on the four training splits.

## Did better labels help?

The audit identified 12,767 automatic rest observations on individual electrodes inside confirmed holds that qualified for extra release emphasis. Of these, 1,738 were sampled in V11.1. A locally quiet electrode can coexist with an active hold. We tested removing that emphasis while retaining the zero target. We also tested smoothing 41,454 supported positive targets and tightening quiet selection from 36,395 to 34,899 provisional negatives before sampling. The [labeling rules](stability.py) leave manual decisions intact.

For each single change we reran fold-local feature selection and training with the same V11.1 model settings. These three additional diagnostic fits are separate from Optuna and cannot win the study. The other rows reproduce trials 1–3. Values are file-weighted validation percentages. A lower V12 loss is better.

| Change from V11.1 | Quiet ≥25 | Soft coverage | Mid survival | Strong survival | Strong gaps | Strong on time | Loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| Control | 5.34% | 79.33% | 76.88% | 86.87% | 28.35% | 60.80% | 0.77468 |
| Remove interior release emphasis | 5.34% | 77.86% | 76.39% | 86.87% | 27.26% | 58.89% | 0.77966 |
| Smooth positive labels only | 5.33% | 77.96% | 76.92% | 88.06% | 22.80% | 60.14% | 0.77895 |
| Stricter quiet labels only | 5.37% | 78.36% | 74.91% | 86.87% | 26.37% | 59.91% | 0.80761 |
| All three label changes | 5.34% | 77.94% | 75.56% | 83.29% | 23.10% | 56.74% | 0.88377 |
| Smooth active output only | 5.34% | 79.33% | 76.88% | 86.87% | 28.35% | 60.80% | 0.76823 |

The strongest isolated label result was the reduction in gaps from smoothing supported positive labels. Soft coverage fell 1.37 percentage points. Combining all three changes hurt strong survival and timely release. Smoother output reduced variation with less disruption. None of these small validation differences establishes statistical superiority across users.

## Historical test after selection

We compared actual C headers on 680 files with 390,019 frames. Of 655 eligible intervals, 60 were effort-specific holds, 90 drags, 500 swipes and five other presses. The core starts 300 ms after pointer down and ends 300 ms before pointer up. The simulated 150 Hz handler carries forward the latest available spectrum. Its calls are more frequent than the recorded PSD updates. We also replayed at 46 and 50 Hz.

* **Coverage** measures the share of core time with any channel at 25 or higher.
* **Score change** measures the average absolute point change over about 100 ms in the strongest channel. Real changes in effort also count. Reporting coverage alongside it prevents an inactive model from looking good.
* **Gaps** require at least 100 ms with all channels below 25. **Survival** measures whether a different rule, two channels at or below 10 for four consecutive calls, releases early. One strong signal can give full coverage while two quiet signals end the simulated press.
* **On time** counts the first simulated release within ±300 ms of the pointer-up marker. Counts below are raw intervals. The remaining percentages give each file the same weight. Pointer time is a proxy for contact.

| Effort | Holds / files | Coverage both | V11.1 change | V12 change | Reduction | In target zone V11.1 → V12 |
|---|---:|---:|---:|---:|---:|---:|
| Soft | 31 / 4 | 56.7% | 5.18 | 4.40 | 15.1% | 29.0% → 29.0% |
| Mid | 15 / 2 | 91.6% | 8.34 | 6.85 | 17.9% | 33.0% → 30.8% |
| Strong | 14 / 4 | 99.8% | 4.57 | 3.97 | 13.1% | 78.3% → 81.5% |

A second measure counted crossings of the 50 and 75 boundaries per second of hold interior. The soft rate fell from 0.34 to 0.26, mid from 2.80 to 1.97 and strong from 2.42 to 2.00. The direction of the 100 ms stability improvement was consistent at both alternative replay rates.

**Where V12 falls short.** The development medians were 43, 70 and 76. The historical test medians changed from 35, 47 and 82 to 33, 45 and 84. The typical mid sample remains in the soft band. The two mid files cover vertical and reverse only. Soft has no reverse file. The workstation shows eligible counts for each effort and position. The effort bands cannot be treated as calibrated grip force.

| Replay outcome, identical for both headers | Gaps | Early releases | On time |
|---|---:|---:|---:|
| Soft | 22/31 | 20/31 | 5/31 |
| Mid | 7/15 | 6/15 | 6/15 |
| Strong | 0/14 | 0/14 | 9/14 |
| Drag | 11/90 | 10/90 | 40/90 |
| Swipe | — | — | 177/500 |

The 16 quiet files were at exactly zero 85.4% of the time and below 25 for 89.4% of the time with either version. Any channel reached 50 for 1.10% of quiet time in V11.1 and 1.09% in V12. The three separate mostly relaxed recordings, which may include light contractions, still reached 25 for 55.2% of horizontal, 0% of vertical and 9.9% of reverse time. One recording per position cannot separate posture from fit or real contraction.

**Stress checks.** At the end of repeating an interior section for a simulated minute, both models had 48.6% soft, 68.1% mid and 91.9% strong coverage. This is a test of adaptation on a loop. It does not simulate real fatigue. The [power sweep](v12_reference/gain_sweep.json) changed linear power before re-encoding the raw PSD. Both headers retained identical activation, release and exact-zero decisions on each perturbed input. V12 had lower score variation in all nine effort-by-perturbation comparisons. The gain changes themselves still affected the readings. These synthetic tests do not reproduce loose electrodes or muscle recruitment during wrist movement.

| Power change by channel | Quiet ≥25 | Soft coverage | Mid coverage | Strong coverage |
|---|---:|---:|---:|---:|
| −3 dB all | 10.58% | 55.3% | 91.8% | 99.8% |
| +3 dB all | 11.22% | 62.7% | 92.5% | 99.8% |
| −3, 0, +3 dB | 10.81% | 58.5% | 92.4% | 99.8% |

## Embedded verification

The Cortex-M4F link check measured **18,505 / 20,480 bytes** of flash, including 13,320 bytes of tree data. This adds 80 bytes to V11.1 and leaves 1,975 bytes. Static RAM was 3,540 bytes and the compiler reported a 904-byte stack bound for the probe. These are model integration estimates using the repository harness. The full application and device timing still need verification.

The exported header compiled in C99 and C++17 smoke tests. The C replay matched the validation implementation at the integer score level with zero mismatches across 390,019 frames. Reset, duplicate handling, channel permutation and isolation checks passed. Of 1,098,016 valid historical channel readings, 559,746 changed integer score, 38,736 changed sides of 50 and 33,171 changed sides of 75. No exact-zero, ≤10 or ≥25 decisions changed. As a compatibility check, we additionally ran both headers across the whole snapshot, including development files. All 5,299,653 valid channel readings retained those three decisions. This second comparison tests implementation consistency only.

Header SHA-256 is `c65027bc876b938dcae7d4e2696946fed85193c7d6f2e1a2392a6a476ebab3d4`.

The firmware uses the existing `t_core.emg_psd[0][3][5]` layout and `lp_activity_predict_probabilities()`. No changes to `core_type_def.h` or the release handler are required. Use the [integration instructions](README.md#v12-hold-stability) for reset, freshness and warmup. Invalid or clipped measurements and warmup can return zero. The validity mask from `lp_activity_v12_update()` helps distinguish those cases. Plausible-looking noise from loose electrodes can remain high. The model cannot establish physical contact.

## Acceptance on the band

1. Save the working [V11.1 header](v111_reference/LP_ACTIVITY.h). Build V12 with the same firmware, handler, compiler options and PSD update cadence. Check actual flash, stack high-water mark and worst execution time on the nRF52832.
2. Record 30 seconds relaxed in each of horizontal, vertical and reverse. Repeat after removing and refitting the band. Keep light contractions separate from true rest.
3. In each position alternate soft, mid and strong efforts. Include both short presses and sustained holds. Record the pointer or a separate contact signal when available. Test horizontal mid and reverse soft explicitly.
4. Press, bend the wrist during the hold, release the fingers and keep the wrist bent for 2, 5 and 10 seconds. Repeat during swipes. Record finger release separately from wrist relaxation. A high score during this interval can be genuine wrist activity.
5. Replay both headers on the same new raw PSD recording if available. With scores alone, alternate matched runs and keep the uncertainty visible. Check relaxed time, mid and strong gaps, release timing and effort changes together. Keep V11.1 if the band shows worse quiet, hold or release behavior. Preserve these new recordings as a fresh test before using them for training.

## Reproduce the checks

Run **Rebuild & train V12** for the complete workflow. Check that the snapshot matches the [manifest](v12_reference/manifest.json). Retain the original source files for timing and use an empty review journal to reproduce the bundled automatic training ledger. To rerun the [label study](v12_reference/label_study.json) or the [compiled power sweep](v12_reference/gain_sweep.json) from the repository root with the default state location, use the active Python environment.

```bash
state=event_workstation/state/lp_activity_v9
folder=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["folder"])' "$state/latest.json")
snapshot="$state/snapshots/$folder"
python -m event_workstation.activity_v9.label_study "$snapshot" > label_study.json
python -m event_workstation.activity_v9.robustness "$snapshot" > gain_sweep.json
```

The label study runs the four single-recipe comparisons on development files. The power sweep reads the frozen V12 and V11.1 headers and the original timing files. It does not train or alter the selected model. The header check in the workstation test suite also recomputes all trial losses and verifies the split, size, selected features and download identity.
