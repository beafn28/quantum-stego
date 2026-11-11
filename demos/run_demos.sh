#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PY="${PY:-python3}"
BOSS="${BOSS:-../data/BOSSbase_1-1.01}"
K="${K:-40}"
K4="${K4:-200}"
R=../results
JSONS="$R/hardware_ibm_kingston/ibm_results.json $R/hardware_ibm_kingston/batch2_11nov/ibm_results_batch2.json $R/hardware_ibm_fez/ibm_results_fez.json $R/hardware_ibm_marrakesh/ibm_results_marrakesh.json"
pause() { [ "${1:-}" = "all" ] && read -r -p $'\n[Enter for the next demo] ' _ || true; }
run() {
  case "$1" in
    1)  "$PY" demo1_key.py "$BOSS/1.pgm" ;;
    2a) "$PY" demo2_shor.py ;;
    2b) "$PY" demo2_detector.py "$BOSS" detectors.npz "$K" ;;
    3)  "$PY" demo3_chips.py $JSONS ;;
    3b) "$PY" demo3b_simulator.py "$R/hardware_ibm_fez/ibm_results_fez.json" 0 ;;
    4)  "$PY" demo4_srl.py "$BOSS" "$K4" ;;
    *)  echo "unknown demo: $1"; exit 1 ;;
  esac
}
if [ $# -ge 1 ]; then run "$1"; else for d in 1 2a 2b 3 3b 4; do run "$d"; pause all; done; fi
