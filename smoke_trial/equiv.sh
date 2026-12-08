#!/bin/bash
# v3. KIND=smoke: ELF identity main / reuse / LLK_TRISC_REUSE=0 / check. KIND=e2e: nightly e2e marker in check mode.
# KIND=hwfree: harness tests with the PR code, then with the key fix reverted.
set -uo pipefail
ROOT=$PWD; T=$ROOT/tt_metal/tt-llk/tests; PT=$T/python_tests; TRIAL=$ROOT/smoke_trial
mkdir -p "$OUT"; BUILD="$RUNNER_TEMP/tt-llk-build"
cd "$PT"
tm() { local label=$1; shift; local s=$(date +%s.%N); "$@" > "$OUT/$label.log" 2>&1; local rc=$?; local e=$(date +%s.%N)
  python3 -c "import json;print(json.dumps({'label':'$label','wall_s':round($e-$s,2),'rc':$rc}))" | tee -a "$OUT/times.jsonl"; tail -3 "$OUT/$label.log"; }
if [[ $KIND == hwfree ]]; then
  H=(-c pytest.ini --rootdir=. --confcutdir=. -p helpers.llk_pytest_plugin --override-ini=log_cli=false -q --tb=line --timeout=120 -p no:cacheprovider)
  export LLK_HARDWARE_FREE=1
  tm hwfree_pr python3 -m pytest "${H[@]}" ../hardware_free/harness/test_config.py
  (cd "$ROOT" && git apply -R smoke_trial/key_fix.diff) && echo reverted
  tm hwfree_reverted python3 -m pytest "${H[@]}" -rf ../hardware_free/harness/test_config.py
  grep -E "^FAILED|passed|failed" "$OUT/hwfree_reverted.log" | tee "$OUT/checks.txt"
  exit 0
fi
cp "$DURATIONS" "$PT/.test_durations"
cp "$PT/helpers/test_config.py" "$RUNNER_TEMP/test_config.pr.py"
SPLIT=(--splits "$NGROUPS" --group "$GROUP"); [[ $ARCH == blackhole ]] && SPLIT+=(--splitting-algorithm least_duration)
if [[ $KIND == e2e* ]]; then MARK="not perf and not quasar and not accuracy"; else MARK="not perf and not nightly and not quasar and not accuracy"; fi
PRODUCE=(python3 -m pytest -q --override-ini=log_cli=false -n auto --dist=worksteal -m "$MARK" "${SPLIT[@]}" --timeout=120 --compile-producer -p no:cacheprovider .)
if [[ $KIND == e2e* ]]; then
  R=check; [[ $KIND == e2e-off ]] && R=0
  rm -rf "$BUILD"; LLK_TRISC_REUSE=$R tm build_check "${PRODUCE[@]}"
  grep -c "LLK_TRISC_REUSE=check" "$OUT/build_check.log" | xargs echo "check-mode failures:" | tee "$OUT/checks.txt"
  ls "$BUILD/trisc"/*.reused 2>/dev/null | wc -l | xargs echo "checked ELFs:" | tee -a "$OUT/checks.txt"
  find "$BUILD" -path '*/elf/*.elf' | wc -l | xargs echo "ELFs:" | tee -a "$OUT/checks.txt"
  exit 0
fi
cp "$TRIAL/main/test_config.py" "$PT/helpers/test_config.py"
rm -rf "$BUILD"; tm build_main "${PRODUCE[@]}"; mv "$BUILD" "$RUNNER_TEMP/build-main"
cp "$RUNNER_TEMP/test_config.pr.py" "$PT/helpers/test_config.py"
tm build_pr "${PRODUCE[@]}"; mv "$BUILD" "$RUNNER_TEMP/build-pr"
LLK_TRISC_REUSE=0 tm build_nodedup "${PRODUCE[@]}"; mv "$BUILD" "$RUNNER_TEMP/build-nodedup"
LLK_TRISC_REUSE=check tm build_check "${PRODUCE[@]}"
grep -c "LLK_TRISC_REUSE=check" "$OUT/build_check.log" | xargs echo "check-mode failures:" | tee "$OUT/checks.txt"
python3 "$TRIAL/compare_elfs.py" "$T/sfpi/compiler/bin/riscv-tt-elf-objcopy" "$RUNNER_TEMP" "$OUT/elfs.json" | tee -a "$OUT/checks.jsonl"
