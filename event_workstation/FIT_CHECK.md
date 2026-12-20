# FIT CHECK workstation — standard regression pipeline

Start `python -m event_workstation` and open [Fit check](http://127.0.0.1:8765/fit-check).
Choose **Auto-label**, then **Train model**. The combined workstation keeps fit-check
results in `state/fit_check/` and shares the login with TAP and muscle activity.

1. **Auto-label**: reads the four dedicated contact-protocol folders in
   DATA/DATA_LONG_PRESS. Existing contact teacher supplies continuous
   per-channel silver targets; uncertain, active and contradictory labels
   are masked. Mixed-contact recordings are never blanket-labeled.
2. **Standard feature extraction**: build_tap_f1_dataset.base_fields,
   tap_f1_features.candidates and FeatureMaker use all common logged firmware
   inputs, full EMG/ACC diff and ratio candidates, absolute WL/RMS and
   standard Lean-lite if available. No new feature arithmetic. Missing fields
   are excluded via the common raw schema. Do not use gesture-specific
   amplitude/placement augmentation: it can change physical contact.
3. **Standard RFE**: select_tap_f1_features shares the same recursive
   elimination and twin removal; continuous F-statistic and mutual information
   replace binary screening. Four development recording folds, RMSE/MAE
   and multi-output RF importances. No held-out targets used for selection.
4. **Train**: train_regression.py reuses train_tap_f1 preprocessing, Optuna
   sampler, budget estimator and export_plus. The latter supports a native
   three-output RandomForestRegressor, with its standard compact format.
   1300 trials by default, configurable FIT_CHECK_TRIALS; FIT_CHECK_THREADS
   defaults to min(8, CPU count). One model predicts all three outputs.
   Native RF requires complete target rows; partial rows are not fabricated.
   Held-out metrics mask unknown targets. The maximum static data size is
   exactly 4096 bytes, using export_plus. The actual linked firmware flash
   includes inference/accessor code and is not measured by the trainer.
5. **Export**: FIT_3CH.h, model.pkl, model_info.json, feature_schema.json,
   rfe_report.json and report.json, with standard export_plus representation
   validation and compiled array-interface parity. The FIT_3CH t_core
   adapter is void, with the standard array function retaining status.

After upgrading from version 1, press Auto-label again. Old label/model
artifacts are preserved but the old hand-picked feature cache is not used.
Results remain under the existing --state directory in fit_check/.
The reserved fold measures recording-level teacher agreement, not
independently measured electrode contact or unseen-person performance.
