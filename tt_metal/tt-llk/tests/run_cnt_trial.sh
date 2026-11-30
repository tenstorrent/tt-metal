#!/usr/bin/env bash
# SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
# TRIAL, do not merge: the hardware counters of a few perf tests at the 8 code positions.
# Usage: run_cnt_trial.sh <job> <split group>
set -uo pipefail

JOB="${1:?usage: run_cnt_trial.sh <job> <split group>}"
GROUP="${2:?usage: run_cnt_trial.sh <job> <split group>}"
LLK="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TMP="${RUNNER_TEMP:-$(mktemp -d)}/cnt"
OUT="$TMP/out"
START=$(date +%s)
mkdir -p "$OUT"
export TT_LLK_DISABLE_ASSERTS=1 LLK_PERF_RUN_TYPES=L1_TO_L1 LLK_CODE_SHIFTS="0 4 8 12 16 20 24 28"
export LLK_WINDOW_HASH=code PERF_KEEP_RUNS=0 PERF_RUN_TAG=p0
export LLK_STOP_AT=$(( START + ${CNT_BUDGET_S:-1320} ))

# Every k-th test of each file, at most <cap> per file.
nodes() {
  local cap=$1
  shift
  (cd "$LLK/tests/python_tests" && pytest --collect-only -q --override-ini=log_cli=false -m "perf and not accuracy" "$@" 2>/dev/null) \
    | grep '::' | sort | awk -F'::' -v cap="$cap" '
      { n[$1]++; line[$1, n[$1]] = $0 }
      END { for (f in n) { k = int((n[f] + cap - 1) / cap); for (i = 1; i <= n[f]; i += k) print line[f, i] } }' | sort
}

# <name> <llk tree> <counters: off|0|1> <node list>
pass() {
  local name=$1 tree=$2 counters=$3 list=$4 t0=$(date +%s) extra=()
  [[ $counters != off ]] && extra=(--dump-perf-counters)
  (
    cd "$tree/tests/python_tests" || exit 1
    export RUNNER_TEMP="$TMP/$name" LLK_OBJ_CACHE="$TMP/$name/objects"
    [[ $counters != off ]] && export LLK_PERF_L1_MUX_GROUP=$counters
    mkdir -p "$LLK_OBJ_CACHE" perf_data
    mapfile -t files < <(cut -d: -f1 "$list" | sort -u)
    args=(-q --override-ini=log_cli=false -m "perf and not accuracy" --timeout=180 --node-list="$list" "${extra[@]}")
    pytest "${args[@]}" --compile-producer -n 10 --junitxml="$LLK/tests/python_tests/pytest-report-cnt-$name-$GROUP-compile.xml" "${files[@]}" \
      || echo "::warning::$name: the compile session failed"
    echo "cnt-time: $name compile $(( $(date +%s) - t0 )) s"
    t1=$(date +%s)
    pytest "${args[@]}" --compile-consumer --dist loadgroup -n 15 --junitxml="$LLK/tests/python_tests/pytest-report-cnt-$name-$GROUP-run.xml" "${files[@]}" \
      || echo "::warning::$name: the run session failed"
    echo "cnt-time: $name run $(( $(date +%s) - t1 )) s"
  )
  mkdir -p "$OUT/$name/raw"
  mv "$tree"/perf_data/runs/p* "$OUT/$name/" 2>/dev/null
  cp -r "$TMP/$name"/tt-llk-build/temp_perf_data* "$OUT/$name/raw/" 2>/dev/null
  cp "$list" "$OUT/$name/nodes.txt"
  echo "cnt-time: $name total $(( $(date +%s) - t0 )) s, $(wc -l < "$list") tests"
}

# <patch> [-R]: a copy of the sources with the patch applied.
variant() {
  VAR="$TMP/var"
  mkdir -p "$VAR"
  tar -C "$LLK/../.." --exclude=tt_metal/tt-llk/tests/sfpi --exclude=tt_metal/tt-llk/perf_data --exclude=__pycache__ \
    -c tt_metal/tt-llk tt_metal/hw tt_metal/hostdevcommon tt_metal/sfpi-version ttnn/cpp/ttnn/operations/experimental | tar -x -C "$VAR"
  (cd "$VAR" && GIT_CEILING_DIRECTORIES="$TMP" git apply ${2:-} "$LLK/tests/cnt_trial/$1") || { echo "::error::$1 does not apply"; exit 1; }
  ln -s "$LLK/tests/sfpi" "$VAR/tt_metal/tt-llk/tests/sfpi"
  VAR="$VAR/tt_metal/tt-llk"
}

MATMUL=(perf_math_matmul.py perf_matmul.py)
check() {
  echo "cnt-time: $(wc -l < "$OUT/nodes.txt") tests listed"
  [[ -s "$OUT/nodes.txt" ]] || { echo "::error::no test collected"; exit 1; }
}
case "$JOB" in
  A0|A1)
    { nodes 100 "${MATMUL[@]}" perf_eltwise_unary_sfpu.py; nodes 80 perf_reduce.py perf_pack.py; } > "$OUT/nodes.txt"
    check
    if [[ $JOB == A0 ]]; then
      pass plain "$LLK" off "$OUT/nodes.txt"
      pass mux0 "$LLK" 0 "$OUT/nodes.txt"
      pass mux0-again "$LLK" 0 "$OUT/nodes.txt"
    else
      pass mux1 "$LLK" 1 "$OUT/nodes.txt"
    fi
    ;;
  nop|incrwc)
    { nodes 200 perf_reduce.py; nodes 32 perf_pack.py; } > "$OUT/nodes.txt"
    check
    variant "$JOB.patch"
    pass self "$LLK" 0 "$OUT/nodes.txt"
    pass var "$VAR" 0 "$OUT/nodes.txt"
    ;;
  pr63390|pr67131)
    nodes 200 "${MATMUL[@]}" > "$OUT/nodes.txt"
    check
    variant "$JOB.patch" -R
    pass self "$LLK" 0 "$OUT/nodes.txt"
    pass var "$VAR" 0 "$OUT/nodes.txt"
    ;;
  big63390|big67131)
    nodes 700 perf_math_matmul.py > "$OUT/nodes.txt"
    check
    variant "pr${JOB#big}.patch" -R
    pass self "$LLK" 0 "$OUT/nodes.txt"
    pass var "$VAR" 0 "$OUT/nodes.txt"
    ;;
  skip)
    exit 0
    ;;
  *)
    echo "unknown job $JOB" >&2
    exit 2
    ;;
esac

mkdir -p "$LLK/perf_data/runs"
mv "$OUT" "$LLK/perf_data/runs/cnt-$JOB"
echo "cnt-time: $JOB total $(( $(date +%s) - START )) s"
