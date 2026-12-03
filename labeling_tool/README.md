# Tap labeling V1

From repository root on Ubuntu:

    python -m pip install -r labeling_tool/requirements.txt
    export LABELING_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
    python -m labeling_tool.server run

Save the token securely for reuse. API listens on 127.0.0.1:8765.
Use an HTTPS reverse proxy or Cloudflare Tunnel; do not publicly expose bare Uvicorn.
Default CORS origin: https://alex00pirotskyi.github.io. No credentials in GitHub.

Smoke run:
    python -m labeling_tool.server run --limit-per-folder 3 --state /tmp/tap-review-smoke

Optional validated contact sidecars:
    python -m labeling_tool.server scan --labels DATA/LABELS/DATA_TAP

Missing contact metadata is research-only. Known two-electrode disconnection quarantines the recording. Sidecar timestamps are checked, but exact sidecar provenance must be verified by operator.

Web: enable GitHub Pages source GitHub Actions, merge branch and manually run Tap labeling web on main with deploy=true. Expected URL https://alex00pirotskyi.github.io/ML/ after successful deployment. Do not overwrite an existing Pages site.
Local: cd labeling_tool/flutter_app; flutter pub get; flutter run -d chrome --web-port 8080
Set LABELING_ORIGINS=http://localhost:8080 on server for local browser.

Keys 1/2/3 = tap/not tap/unsure; Space skip; Z undo; E reveal evidence.
Default view hides folder, pointer, beat and detection sources.
Overview exports immutable event decisions JSONL and manifest into labeling_tool/state/exports.

New stable SHA-based file folds approximately stratified by folder; fold 0 never queued/exported. Not compatible with existing person-fold teachers. No teacher votes, automated labels, family propagation, trainer integration or row-level onset labels yet. Current main lacks the proposed tap_signal and file-fold roadmap. Candidate detector is unvalidated on actual recordings. No production scripts changed. Original data read-only. Back up state using consistent SQLite backup.

Tests: python -m pytest -q labeling_tool/tests
CI compiles Flutter and runs synthetic API tests. Real dataset validation and deployment remain necessary.
