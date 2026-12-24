# From the activated Python environment, run make to update and restart the workstation.
.DEFAULT_GOAL := workstation

# TAP training on the server.
#
#   make train      update the code, then start the TAP training in the background (scripts/train_tap_f1.sh):
#                   1. fold roadmap of recording FILES, gesture aware (fold_split.py; people are never a split unit)
#                   2. labels once -> no WL -> candidates (ACC diffs / ratios, EMG diffs inside one channel, Lean-lite)
#                      with the band / contact / hum / rotation augmentation on the training folds -> feature
#                      elimination (RFE) -> the CSVs (build_tap_f1_dataset.py -> DATA/DATA_TAP_F1)
#                   3. the legacy F1 trainer, unchanged but for the data / roadmap paths and one line that drops
#                      unknown rows (train_tap_f1.py: Optuna LightGBM + XGBoost, F1 at 0.85 + size, max 96 KB)
#                   4. back test: the held-out fold through the firmware tap logic, clean and with band changes;
#                      picks the model and its thresholds (backtest_tap_f1.py -> TAP_MODELS_F1_FILEFOLDS/backtest.md)
#                   5. firmware files in the firmware's layout (firmware_templates/): core_type_def.h, tap_gestures.h
#                      (the back test's thresholds), the chosen <tag>_model.h, model_execution.c; compiled and replayed
#                      in C against the back test (export_tap_bundle.py -> TAP_MODELS_F1_FILEFOLDS/firmware/BUNDLE.md)
#                   A previous TAP_MODELS_F1_FILEFOLDS is renamed .done_<time>; nothing is overwritten.
#   make status     is it running, which step, how many trials, last lines
#   make stop       stop every running training (also ones started by hand)
#   make smoke      the whole chain on 2 recordings per folder and fold, 8 trials, in /tmp (a few minutes)
#   make labels-zip the labelled TAP and SWIPE recordings in one zip, to look at the labels by hand: every recording
#                   as recorded + a tap_label column (1 tap / 0 not a tap / -1 left out) from make train's labeller
#                   and LABELS; copies of other recordings left out (export_tap_labels.py ->
#                   TAP_LABELED_<labels>_<date>.zip; ZIP=out.zip to name it)
#
# Settings (the 2026-12-02 recipe: the 11-29 one, which worked on the device, with tight labels and the back test that
# counts tap-like movement; research/gesture/TAP_VERIFIED_LABELS.md):
#   LABELS=tight       signal labels, only taps two votes back: the pointer or the beat says when, the tap teacher says
#                      it looks like a tap (each recording scored by the teacher's file fold that never saw it); a press
#                      or rhythm tap the teacher does not back is left out, neither tap nor "not a tap" (~6% of the taps
#                      pressed teaches: 4 in 10 weak presses, 1 in 6 second taps, 3 in 100 crisp presses); a short taught
#                      block (0.3 decades, 40 ms); jolts that look like a tap under no press stay "not a tap". 5 held-out
#                      folds: as many taps as the 11-29 labels at the same false-tap rate, +1.3 points where 10% of the
#                      tap-like movement clicks, and no more of it held at 1.00 (2.0% vs 2.1%)
#   LABELS=confident   tight with the usual taught block (0.4 decades, 50 ms): +0.6 points of taps, 4.2% held at 1.00
#   LABELS=pressed     every press the signal backs is a tap (weak presses too), without the teacher's vote
#   LABELS=pressed_wide  pressed with a wider taught block (0.8 decades, 80 ms): +1.6 points of taps at 1 false
#                      tap/min, the same on tap-like movement, but 6% of it held at 1.00 (legacy 2.1%)
#   LABELS=verified    pressed + a tap-like jolt on an empty beat that the tap teacher also calls a tap (~25 taps more)
#   LABELS=legacy      the 11-29 labels (weak presses taught as "not a tap")
#   LABELS=golden      the 11-30 labels that failed on the device: tap-like jolts and the rows around each tap left out
#                      (research/gesture/TAP_GOLDEN_RECIPE.md); to try it: make train LABELS=golden NEGW=1
#   LABELS=v10rescue   your old labeller, unchanged, on the repaired pointer
#   LABELS=v10         your old labeller exactly
#   FEATURES=rfe       the inputs the feature elimination keeps (default): candidates are the raw ACC fields, every
#                      ACC-ACC diff and ratio, EMG diffs (EMG=) and Lean-lite; report in DATA/DATA_TAP_F1/_build/
#   FEATURES=newacc    fixed: raw fields + the legacy model's 64 diff / ratio inputs + 31 ACC ratios (no elimination)
#   FEATURES=leg       fixed, without the ACC ratios;  FEATURES=new  + EMG diffs;  FEATURES=lite  + Lean-lite
#   WL=0               WL, WL_head and WL_tail removed: no input on p_core->wl / wl_head / wl_tail (3 channels,
#                      9 fields) or their 9 ratios (default; WL-led models did worse on the device); the bundle
#                      refuses a model that reads one. Lean-lite (relative, log scale) stays: LITE=0 drops it too.
#                      WL=1 allows the 9 WL fields and WL ratios
#   LITE=1             Lean-lite among the candidates (default; core_type_def.h computes it); LITE=0 without
#   EMG=within         EMG PSD only as diffs inside one channel: over time and zone vs zone (default, 3237
#                      candidates); no absolute EMG code, no channel-vs-channel pair, which move with band placement,
#                      contact and power-grid hum (research/gesture/EMG_PSD_ROBUST_FEATURES.md). EMG=robust: only
#                      over time (diff, ratio). EMG=all: every EMG pair and the absolute codes (the 2026-11-27 pool)
#   AUG=1              every training-fold recording gets one band placement / contact / hum / rotation change
#                      (tap_f1_augment.py; the held-out fold stays as recorded). AUG=0: off
#   RFE_ROWS=400000    rows of the training folds the feature elimination looks at
#   TAPROWS=0.5        TAP / SWIPE recordings train on every 2nd row: the legacy model's data mix, half the rows from
#                      movement recordings (today's data has a third; all rows: TAPROWS=1)
#   HANDW=3            training weight of the rows of tap-on-hand recordings: the jolt of a tap without the muscle
#                      burst, the worst false taps (research/gesture/TAP_ON_HAND.md). HANDW=1: none. With the golden
#                      labels still +2.1 points of taps at the same false-tap rate, tap on hand -2.7 to -3.0 false
#                      taps/min where the back test picks (x2: most of the gain lost, x5: no sure gain)
#   FISTW=3            training weight of the rows of fist recordings: the muscle burst without the jolt, the
#                      counterweight (HANDW alone trades fist false taps for tap-on-hand ones). FISTW=1: none
#   FINGERW=1          training weight of the rows of the other FINGER recordings (2: finger false taps down, fist
#                      and tap on hand up, no net gain)
#   NEGW=0.5           training weight of the not-a-tap rows of TAP / SWIPE recordings ...
#   NEGROWS=edge       ... only those from 200 ms before to 300 ms after a labelled tap top (the rise and the tail;
#                      the rows between taps keep 1); NEGROWS=all: every one of them. NEGW=1: as before
#                      (research/gesture/TAP_NEG_WEIGHT.md; with LABELS=golden use 1: its labels leave those rows out).
#                      The CSVs carry the weight column; the trainer fits with it
#   TRIALS=100         Optuna trials per model family
#   OBJECTIVE=f1       Optuna's first objective (the second is the model size): f1 = F1 at 0.85 (default),
#                      brier = Brier skill, logloss = log-loss skill of the validation rows (research/gesture/
#                      TAP_METRICS.md, TAP_BRIER_BUDGET.md)
#   RULE=u             how the back test picks the model and FIRE: u = the best taps - 2 x false taps per minute
#                      (default, FIRE 0.60-0.95); budget = the most taps whose false taps + 1 SE stay under BUDGET
#                      per minute (mean over the movement kinds, fist, finger and tap on hand twice; FIRE 0.25-0.95;
#                      BACKTEST_FIRE_MAX=1.00 in the environment: up to 1.00)
#   RUNS=4             the tap rule (tap_gestures.h, 12-02, model runs only, no clock): a tap when the mean of the
#                      last RUNS scores reaches FIRE (TG_WINDOW_RUNS, ~18 ms of signal, never one sample); after a
#                      tap the mean must fall below 0.50 first; a tap within 120 runs (~0.5 s) of the last one needs
#                      only FIRE - 0.15 (2nd tap of a double, fast series). The back test picks FIRE for it
#   BUDGET=1           false taps per minute for RULE=budget
#   HOLD=device        the back test replays the rule's runs as long as they last on the device: the device's 225
#                      model runs a second are fewer rows of a recording, which lost ~20% of its rows over BLE (median
#                      174 of ~215-225 rows/s): runs x rows/s / 225 rows. HOLD=rows: one recorded row = one run (before
#                      12-01; the paper's hold was stricter than the device's: +20-40% false taps on the device)
#   FIRESE=0           FIRE per model: the best U (12-02: the device found the cautious pick too strict twice);
#                      FIRESE=1: the highest FIRE within one standard error of the best U (before 12-02)
#   LIKEW=2            tap-like movement in the back test: jolts with the tap signature under no press, off the beat,
#                      in the TAP recordings that follow their metronome (the kind the device clicked on); the share
#                      that gets a click, at 60 a minute, is added to the false rate in U with weight LIKEW of the
#                      movement kinds' 10 (research/gesture/TAP_VERIFIED_LABELS.md). LIKEW=0: reported only
#   make train LABELS=v10 FEATURES=leg TAPROWS=1    exactly the old pipeline's labels, inputs and mix, on file folds
#
#   make train-unified RECIPE=final14top KB= ALT_KB= TARGET= FIST= CERTAIN= LIMIT= EXTRA=
#                   the previous pipeline (research/gesture/train_unified.py; recipes and settings in
#                   research/gesture/PIPELINE.md); make status / stop cover both
RECIPE ?= final14top
LIMIT  ?=
override SPLIT := file# fixed: splits and folds by recording file only (a person split is not allowed)
ALT_KB ?= 10
EXTRA  ?=
PYTHON ?= python
PULL   ?= 1
TARGET ?=
KB     ?=
CERTAIN ?=
FIST   ?=
# tree-count range for KB: up to 25 trees per KB (at least 400), so small trees can fill a big budget
COMMA  := ,
NEST    = 80$(COMMA)$(shell echo $$(( $(KB) * 25 > 400 ? $(KB) * 25 : 400 )))
FORCE  ?= 0

SCRIPT := research/gesture/train_unified.py
LOGDIR := logs
LOG    := $(LOGDIR)/tap_$(RECIPE)_split$(SPLIT)_$(shell date +%Y%m%d_%H%M%S).log
PIDFILE := $(LOGDIR)/train.pid
# a python process running the trainer (anchored, so shells and editors that mention the file do not match)
TRAIN_RE := ^[^ ]*python[0-9.]* .*(train_unified|train_tap_f1|build_tap_f1_dataset|evaluate_tap_f1|backtest_tap_f1|export_tap_bundle)\.py|^(ba)?sh [^ ]*train_tap_f1\.sh
LABELS   ?= tight
FEATURES ?= rfe
TAPROWS  ?= 0.5
WL       ?= 0
LITE     ?= 1
EMG      ?= within
AUG      ?= 1
HANDW    ?= 3
FISTW    ?= 3
FINGERW  ?= 1
NEGW     ?= 0.5
NEGROWS  ?= edge
RFE_ROWS ?= 400000
TRIALS   ?= 100
OBJECTIVE ?= f1
RULE     ?= u
BUDGET   ?= 1
RUNS     ?= 4
FIRESE   ?= 0
HOLD     ?= device
LIKEW    ?= 2
ZIP      ?=
F1_LOG   := $(LOGDIR)/tap_f1_$(LABELS)_$(FEATURES)_rows$(TAPROWS)_wl$(WL)_lite$(LITE)_emg$(EMG)_aug$(AUG)_hand$(HANDW)_fist$(FISTW)_finger$(FINGERW)_neg$(NEGW)$(NEGROWS)_$(OBJECTIVE)_$(RULE)_runs$(RUNS)$(HOLD)_like$(LIKEW)_$(shell date +%Y%m%d_%H%M%S).log

PORT ?= 8765

.PHONY: workstation stop-workstation
workstation:
	@if [ "$(PULL)" = "1" ]; then git pull --ff-only origin "$$(git branch --show-current)"; fi
	@$(PYTHON) -m event_workstation.restart --port "$(PORT)"

stop-workstation:
	@$(PYTHON) -m event_workstation.restart --stop

.PHONY: train train-unified status stop smoke labels-zip

train:
	@running=$$(pgrep -af '$(TRAIN_RE)'); \
	if [ -n "$$running" ] && [ "$(FORCE)" != "1" ]; then \
	  echo "A training is already running:"; echo "$$running"; \
	  echo "Wait for it to finish (make status), or start anyway with: make train FORCE=1"; exit 1; fi
	@if [ "$(PULL)" = "1" ]; then git pull --ff-only; fi
	@mkdir -p $(LOGDIR)
	@TAP_F1_LABELS=$(LABELS) TAP_F1_FEATURES=$(FEATURES) TAP_F1_TAP_ROW_SHARE=$(TAPROWS) TAP_F1_WL=$(WL) TAP_F1_LITE=$(LITE) TAP_F1_EMG=$(EMG) TAP_F1_AUG=$(AUG) \
	  TAP_F1_HAND_WEIGHT=$(HANDW) TAP_F1_FIST_WEIGHT=$(FISTW) TAP_F1_FINGER_WEIGHT=$(FINGERW) TAP_F1_NEG_WEIGHT=$(NEGW) TAP_F1_NEG_ROWS=$(NEGROWS) \
	  TAP_F1_RFE_ROWS=$(RFE_ROWS) LEGACY_N_TRIALS=$(TRIALS) TAP_F1_OBJECTIVE=$(OBJECTIVE) BACKTEST_RULE=$(RULE) BACKTEST_BUDGET=$(BUDGET) BACKTEST_WINDOW_RUNS=$(RUNS) BACKTEST_FIRE_SE=$(FIRESE) BACKTEST_HOLD=$(HOLD) BACKTEST_TAPLIKE_WEIGHT=$(LIKEW) PYTHON=$(PYTHON) \
	  nohup bash scripts/train_tap_f1.sh > $(F1_LOG) 2>&1 & echo $$! > $(PIDFILE)
	@ln -sfn $(notdir $(F1_LOG)) $(LOGDIR)/latest.log
	@echo "Started: TAP F1 pipeline labels=$(LABELS) features=$(FEATURES) tap_rows=$(TAPROWS) wl=$(WL) lite=$(LITE) emg=$(EMG) aug=$(AUG) hand_weight=$(HANDW) fist_weight=$(FISTW) finger_weight=$(FINGERW) neg_weight=$(NEGW) ($(NEGROWS)) trials=$(TRIALS) objective=$(OBJECTIVE) rule=$(RULE) budget=$(BUDGET) runs=$(RUNS) fire_se=$(FIRESE) hold=$(HOLD) tap-like weight=$(LIKEW)"
	@echo "PID $$(cat $(PIDFILE)), log $(F1_LOG)"
	@sleep 20; \
	if kill -0 $$(cat $(PIDFILE)) 2>/dev/null; then \
	  echo "Running. Check progress with: make status"; \
	else \
	  echo "The training stopped right away. Last lines of the log:"; tail -n 30 $(F1_LOG); exit 1; fi

smoke:
	@rm -rf /tmp/tap_f1_smoke && mkdir -p /tmp/tap_f1_smoke/DATA
	$(PYTHON) fold_split.py build
	cp DATA/fold_roadmap_files.json /tmp/tap_f1_smoke/DATA/
	$(if $(filter 0,$(LITE)),,$(PYTHON) -u -c "import sys; sys.path.insert(0, 'research/gesture'); import generate_lean8_features as G; G.generate_tree(G.RAW_TAP, G.OUT_TAP)")
	$(PYTHON) build_tap_f1_dataset.py --out /tmp/tap_f1_smoke/DATA/DATA_TAP_F1 --limit 2 --labels $(LABELS) --features $(FEATURES) --tap-row-share $(TAPROWS) --wl $(WL) --emg $(EMG) --aug $(AUG) --hand-weight $(HANDW) --fist-weight $(FISTW) --finger-weight $(FINGERW) --neg-weight $(NEGW) --neg-rows $(NEGROWS) $(if $(filter 0,$(LITE)),--no-lite,)
	cd /tmp/tap_f1_smoke && LEGACY_N_TRIALS=8 TAP_F1_OBJECTIVE=$(OBJECTIVE) $(PYTHON) -u $(CURDIR)/train_tap_f1.py
	BACKTEST_RULE=$(RULE) BACKTEST_BUDGET=$(BUDGET) BACKTEST_WINDOW_RUNS=$(RUNS) BACKTEST_FIRE_SE=$(FIRESE) BACKTEST_HOLD=$(HOLD) BACKTEST_TAPLIKE_WEIGHT=$(LIKEW) $(PYTHON) backtest_tap_f1.py /tmp/tap_f1_smoke/TAP_MODELS_F1_FILEFOLDS --data /tmp/tap_f1_smoke/DATA/DATA_TAP_F1
	$(PYTHON) export_tap_bundle.py /tmp/tap_f1_smoke/TAP_MODELS_F1_FILEFOLDS --data /tmp/tap_f1_smoke/DATA/DATA_TAP_F1
	@$(PYTHON) -c "import json,sys; p=json.load(open('/tmp/tap_f1_smoke/TAP_MODELS_F1_FILEFOLDS/firmware/bundle.json'))['parity']; sys.exit(0 if p['identical_files'] == p['files'] else 'C replay differs from the back test')"
	@echo "smoke OK: /tmp/tap_f1_smoke/TAP_MODELS_F1_FILEFOLDS/firmware"

labels-zip:
	$(PYTHON) export_tap_labels.py --labels $(LABELS) $(ZIP)

train-unified:
	@if [ "$(RECIPE)" = "final" ]; then echo "RECIPE=final is a FAILED experiment (no mid / strong taps on the band, 2026-11-26). Use the default."; exit 1; fi
	@for kb in $(KB) $(ALT_KB); do if awk -v k="$$kb" 'BEGIN{exit !(k * 1024 > 102400)}'; then \
	  echo "$$kb KB exceeds the device maximum MAX_MODEL_SIZE_BYTES = 102400 (100 KB)"; exit 1; fi; done
	@running=$$(pgrep -af '$(TRAIN_RE)'); \
	if [ -n "$$running" ] && [ "$(FORCE)" != "1" ]; then \
	  echo "A training is already running:"; echo "$$running"; \
	  echo "Wait for it to finish (make status), or start anyway with: make train FORCE=1"; exit 1; fi
	@if [ "$(PULL)" = "1" ]; then git pull --ff-only; fi
	@MUDRA_TAP_RECIPE=$(RECIPE) MUDRA_SPLIT=$(SPLIT) MUDRA_ALT_BUDGET_KB=$(ALT_KB) $(if $(TARGET),MUDRA_TAP_FALSE_PER_MIN_TARGET=$(TARGET)) $(if $(LIMIT),MUDRA_TAP_MOVEMENT_LIMIT=$(LIMIT)) $(if $(CERTAIN),MUDRA_TAP_CERTAIN=$(CERTAIN)) $(if $(FIST),MUDRA_TAP_FIST_WEIGHT=$(FIST)) $(if $(KB),MUDRA_MODEL_BUDGET_KB=$(KB) MUDRA_N_ESTIMATORS=$(NEST)) $(EXTRA) \
	  $(PYTHON) research/gesture/prepare_run.py
	@mkdir -p $(LOGDIR)
	@MUDRA_TAP_RECIPE=$(RECIPE) MUDRA_SPLIT=$(SPLIT) MUDRA_ALT_BUDGET_KB=$(ALT_KB) $(if $(TARGET),MUDRA_TAP_FALSE_PER_MIN_TARGET=$(TARGET)) $(if $(LIMIT),MUDRA_TAP_MOVEMENT_LIMIT=$(LIMIT)) $(if $(CERTAIN),MUDRA_TAP_CERTAIN=$(CERTAIN)) $(if $(FIST),MUDRA_TAP_FIST_WEIGHT=$(FIST)) $(if $(KB),MUDRA_MODEL_BUDGET_KB=$(KB) MUDRA_N_ESTIMATORS=$(NEST)) $(EXTRA) \
	  nohup $(PYTHON) -u $(SCRIPT) > $(LOG) 2>&1 & echo $$! > $(PIDFILE)
	@ln -sfn $(notdir $(LOG)) $(LOGDIR)/latest.log
	@echo "Started: recipe=$(RECIPE) split=$(SPLIT) alt_kb=$(ALT_KB) $(if $(TARGET),target=$(TARGET)) $(if $(LIMIT),limit=$(LIMIT)) $(if $(CERTAIN),certain=$(CERTAIN)) $(if $(FIST),fist_weight=$(FIST)) $(if $(KB),kb=$(KB)) $(EXTRA)"
	@echo "PID $$(cat $(PIDFILE)), log $(LOG)"
	@sleep 20; \
	if kill -0 $$(cat $(PIDFILE)) 2>/dev/null; then \
	  echo "Running. Check progress with: make status"; \
	else \
	  echo "The training stopped right away. Last lines of the log:"; tail -n 30 $(LOG); exit 1; fi

status:
	@running=$$(pgrep -af '$(TRAIN_RE)'); \
	if [ -n "$$running" ]; then echo "Running:"; echo "$$running"; else echo "No training running."; fi
	@if [ -e $(LOGDIR)/latest.log ] && grep -q 'TAP_F1 1/[45]' $(LOGDIR)/$$(readlink $(LOGDIR)/latest.log); then \
	  log=$(LOGDIR)/$$(readlink $(LOGDIR)/latest.log); \
	  echo "Log: $$log"; \
	  echo "Step: $$(grep 'TAP_F1 ' $$log | tail -n 1)"; \
	  echo "Optuna trials finished: $$(grep -c 'Trial [0-9]* finished' $$log)"; \
	  grep 'Trial [0-9]* finished' $$log | tail -n 2 | cut -c1-200; \
	  if grep -q 'TAP_F1_DONE' $$log; then echo "FINISHED:"; head -n 20 TAP_MODELS_F1_FILEFOLDS/firmware/BUNDLE.md 2>/dev/null || cat TAP_MODELS_F1_FILEFOLDS/event_eval.md 2>/dev/null; fi; \
	  if grep -q 'TAP_F1_FAILED\|Traceback' $$log; then echo "ERROR in the log:"; tail -n 15 $$log; fi; \
	  echo "Last line: $$(tail -n 1 $$log | cut -c1-200)"; \
	elif [ -e $(LOGDIR)/latest.log ]; then \
	  log=$(LOGDIR)/$$(readlink $(LOGDIR)/latest.log); \
	  echo "Log: $$log"; \
	  echo "Trials done: $$(grep -c 'UNIFIED_TRIAL ' $$log)"; \
	  grep 'UNIFIED_TRIAL ' $$log | tail -n 3; \
	  if grep -q 'UNIFIED_BOTH_READY' $$log; then echo "FINISHED:"; grep 'UNIFIED_BOTH_READY' $$log | tail -n 1; fi; \
	  if grep -q 'Traceback' $$log; then echo "ERROR in the log:"; tail -n 15 $$log; fi; \
	  echo "Last line: $$(tail -n 1 $$log | cut -c1-200)"; \
	else echo "No log yet: start with make train"; fi

stop:
	@pids=$$(pgrep -f '$(TRAIN_RE)'); \
	if [ -z "$$pids" ]; then echo "No training running."; exit 0; fi; \
	echo "Stopping:"; pgrep -af '$(TRAIN_RE)'; kill $$pids; \
	for i in 1 2 3 4 5 6 7 8 9 10; do pgrep -f '$(TRAIN_RE)' >/dev/null || break; sleep 1; done; \
	if pgrep -f '$(TRAIN_RE)' >/dev/null; then echo "Still running after 10 s:"; pgrep -af '$(TRAIN_RE)'; exit 1; \
	else echo "Stopped."; fi; rm -f $(PIDFILE)
