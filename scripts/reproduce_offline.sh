#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PY="${PY:-python3}"
R=../results
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

"$PY" -m pytest -q ../tests

cp -R "$R"/hardware_ibm_* "$TMP"/
"$PY" warden_cross_run.py "$TMP" >/dev/null
"$PY" hardware_ci.py "$TMP" >/dev/null
"$PY" warden_theory.py "$TMP" >/dev/null
"$PY" error_budget.py "$TMP" >/dev/null

status=0
for d in cross_run_warden hardware_ci warden_theory error_budget; do
  "$PY" compare_results.py "$TMP/$d" "$R/$d" "$d.json" || status=1
done
exit $status
