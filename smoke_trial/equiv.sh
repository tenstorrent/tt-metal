#!/bin/bash
# v2: ELF identity of the smoke-leg builds: main code, PR code, PR code with LLK_TRISC_REUSE=0.
set -uo pipefail
ROOT=$PWD; T=$ROOT/tt_metal/tt-llk/tests; PT=$T/python_tests; TRIAL=$ROOT/smoke_trial
mkdir -p "$OUT"; BUILD="$RUNNER_TEMP/tt-llk-build"
MARK="not perf and not nightly and not quasar and not accuracy"
SPLIT=(--splits "$NGROUPS" --group "$GROUP"); [[ $ARCH == blackhole ]] && SPLIT+=(--splitting-algorithm least_duration)
cp "$DURATIONS" "$PT/.test_durations"
cp "$PT/helpers/test_config.py" "$RUNNER_TEMP/test_config.pr.py"
cd "$PT"
PRODUCE=(python3 -m pytest -q --override-ini=log_cli=false -n auto --dist=worksteal -m "$MARK" "${SPLIT[@]}" --timeout=60 --compile-producer -p no:cacheprovider .)
tm() { local label=$1; shift; local s=$(date +%s.%N); "$@" > "$OUT/$label.log" 2>&1; local rc=$?; local e=$(date +%s.%N)
  python3 -c "import json;print(json.dumps({'label':'$label','wall_s':round($e-$s,2),'rc':$rc}))" | tee -a "$OUT/times.jsonl"; tail -2 "$OUT/$label.log"; }
cp "$TRIAL/main/test_config.py" "$PT/helpers/test_config.py"
rm -rf "$BUILD"; tm build_main "${PRODUCE[@]}"; mv "$BUILD" "$RUNNER_TEMP/build-main"
cp "$RUNNER_TEMP/test_config.pr.py" "$PT/helpers/test_config.py"
tm build_pr "${PRODUCE[@]}"; mv "$BUILD" "$RUNNER_TEMP/build-pr"
LLK_TRISC_REUSE=0 tm build_nodedup "${PRODUCE[@]}"; mv "$BUILD" "$RUNNER_TEMP/build-nodedup"
ls "$RUNNER_TEMP/build-nodedup/trisc" 2>/dev/null | wc -l | xargs echo "nodedup trisc store entries (expect 0):" | tee -a "$OUT/checks.txt"
python3 "$TRIAL/compare_elfs.py" "$T/sfpi/compiler/bin/riscv-tt-elf-objcopy" "$RUNNER_TEMP" "$OUT/elfs.json" | tee -a "$OUT/checks.jsonl"
