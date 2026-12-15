#!/bin/bash
# K-B1 kernel-source mutants on the ttsim ladder (CPU only): deliberately broken COPIES of commit_wide.cpp (QWEN4_GDN_COMMIT_WIDE_KERNEL_DIR, scratch dir; the audited source is never touched) must each be
# detected by wide_smoke.py (a bad check, a non-zero rc, or a hang = sim timeout rc 124); the control (no edit) must pass.   bash wide_sim_mutants.sh [TREE]     ONE sim job at a time, ~20-40 s each.
set -u
TREE=${1:-/home/ttuser/ssinghal/wt/qwen4_wide_b}; K=$TREE/models/demos/blackhole/qwen4_35b_a3b/ttnn/fused/gdn_commit/kernels/commit_wide.cpp
OUT=${OUT:-/home/ttuser/ssinghal/qwen4_program/dfl_kb1/sim}; S=${SCRATCH:-/tmp/claude-1000/s/813271659990/scratchpad}/kb1_mut; mkdir -p "$OUT" "$S"
PY=${PY:-/home/ttuser/ssinghal/main/tt-metal/python_env/bin/python}; SMOKE=models/demos/blackhole/qwen4_35b_a3b/tests/perf/commit/wide_smoke.py
edit() { # edit <name> <old> <new>   (exact, must occur once)
  mkdir -p "$S/$1"; python3 - "$K" "$S/$1/commit_wide.cpp" "$2" "$3" <<'PY'
import sys
src, dst, old, new = sys.argv[1:5]
s = open(src).read()
assert s.count(old) == 1, f"mutation target must occur once, found {s.count(old)}: {old!r}"
open(dst, "w").write(s.replace(old, new))
PY
}
run() { # run <name> : returns 0 if the smoke passed (mutant NOT detected)
  ( cd "$TREE" && nice -n 19 taskset -c 12,13 /home/ttuser/ssinghal/qwen4_program/bin/sim.sh run kb1_mut_$1 -t 170 -- env PYTHONPATH="$TREE" QWEN4_GDN_COMMIT_WIDE_KERNEL_DIR="$S/$1" TT_METAL_OPERATION_TIMEOUT_SECONDS=120 OMP_NUM_THREADS=1 "$PY" $SMOKE --label kb1_mut_$1 --W 8 --rows 4 --layers 1 --cap-cores 4 ) > "$OUT/mut_$1.log" 2>&1
  rc=$?; bad=$(grep -c '"ev": "check", .*"ok": false' "$OUT/mut_$1.log"); ok=$(grep -c '"ev": "check", .*"ok": true' "$OUT/mut_$1.log")
  echo "$1: rc=$rc ok=$ok bad=$bad"; [ $rc = 0 ] && [ "$bad" = 0 ] && [ "$ok" -gt 0 ]
}
while ! grep -q '^MATRIX' "$OUT/matrix.out" 2>/dev/null; do sleep 20; done   # one sim at a time: wait for the matrix
fail=0
mkdir -p "$S/control"; cp "$K" "$S/control/commit_wide.cpp"; run control || { echo "CONTROL FAILED"; exit 2; }
M() { # M <name> <old> <new>: the mutant must be detected
  edit "$1" "$2" "$3" || { echo "$1: EDIT FAILED"; fail=1; return; }
  if run "$1"; then echo "  -> $1 NOT DETECTED"; fail=1; else echo "  -> $1 detected"; fi
}
M b_from_n        'page_l1(set, 2), page_l1(set, n + 1), lane' 'page_l1(set, 2), page_l1(set, n), lane'
M c_from_n_plus_1 'page_l1(set, 3), page_l1(set, n + 2), lane' 'page_l1(set, 3), page_l1(set, n + 1), lane'
M no_clamp        'return word < W ? word : W;' 'return word;'
M snap_stride_w   '(lane_of(j) * (W - 1) + n - 1) * heads + head_of(j)' '(lane_of(j) * W + n - 1) * heads + head_of(j)'
M copy_full       'n >= 1 && n < W' 'n >= 1 && n <= W'
M copy_idle       'n >= 1 && n < W' 'n < W'
M write_roles_up  '{.page_id = d * pages + page}' '{.page_id = (d + 1) * pages + page}'
M set_short       'constexpr uint32_t set_pages = W + 2;' 'constexpr uint32_t set_pages = W + 1;'
M patch_n1        'if (n >= 2) {' 'if (n >= 3) {'
M state_to_snap   '{.page_id = state_page(j)}' '{.page_id = state_page(j) + tiles_per_chunk}'
echo "MUTANTS $([ $fail = 0 ] && echo ALL_DETECTED || echo SOME_MISSED)"; exit $fail
