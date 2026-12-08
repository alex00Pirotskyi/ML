# FIT CHECK workstation

Open the FIT CHECK tab in the default TAP workstation. The existing TAP
review/training behavior and database are unchanged.

1. Auto-label reads only DATA/DATA_LONG_PRESS/{CONNECTED,DISCONNECTED,LOOSE,TABLE}.
   It uses the existing out-of-person contact teacher and REST/OFF evidence;
   uncertain, active and contradictory channel labels are excluded (-1).
   The teacher score is continuous silver supervision, not calibrated physical
   contact quality. Mixed-contact files are never blanket-labeled.
2. Train model uses one shared LightGBM regression model on per-channel raw
   firmware fields, weighted MSE and 100 Optuna trials across development
   recording folds. Fold 0 is held out from optimization. Candidate feature
   subsets reduce the input footprint; the smallest near-best model is favored.
3. Download FIT_3CH.h, report.json and model.txt. The C header uses one model
   three times with the required fit_3ch_predict_probabilities interface.
   The 4 KiB limit applies to model constant arrays, not total linked ARM flash.
   The training job compiles the actual C header and checks Python/C parity
   when a host compiler is available. Measure linked firmware flash and
   validate live electrode-contact behavior before production use.

State is stored under the existing --state directory in fit_check/.
The job is explicit, persistent across server restarts, and independent of TAP
jobs. Existing authentication is reused. No source recordings are modified.
The pre-existing claude_research_lp/models/contact_fold*.txt files and the
PSD-mean logging columns are required for offline labeling; the deployed
student does not require PSD mean. Skipped files and duplicate paths are
reported. The evaluation measures teacher agreement, not physical ground
truth. An independent per-electrode disconnect protocol is still needed.
