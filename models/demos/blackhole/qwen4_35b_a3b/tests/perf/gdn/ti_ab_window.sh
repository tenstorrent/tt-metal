#!/bin/bash
# G2 chip window (K-A, D-722): the TOKEN-IDENTITY A/B of the chunked GDN verify round (KA_DESIGN.md 7.1, gate TI).  NOT RUN by the builder; needs gdn_step.KERNEL_REAL (the G-A1 kernel) for a verdict (the census stub gives STUB).
#   bash ti_ab_window.sh a|b|c|cmp|all     PROMPTS=<json: >= 100 token-id lists, each >= PLEN ids> [PLEN=128] [NEW=256] [CONTEXT=2048] [IDLE=4]
#   a    arm A: non-speculative AR (Qwen4Model.generate, plain production path) + the top-2 logit margins (eager steps)   -> $OUT/arm_a.json     (<= 60 min, 4 chips)
#   b    arm B: QWEN4_WIDE=8 QWEN4_WIDE_GDN=chunk QWEN4_GDN_COMMIT_WIDE=1 (K = 7, chunked verify + V2 commit), teacher forced   -> $OUT/arm_b.json (<= 60 min)
#   c    arm C: QWEN4_WIDE=8 (K = 7, SERIAL verify + where-chain commit), same loop                                       -> $OUT/arm_c.json     (<= 60 min)
#   cmp  host only: the verdict of the five gates from the three json files                                              -> $OUT/verdict.json
#   all  a, b, c, cmp in one claim (<= 170 min of chips)
# exit: 0 TI PASS | 1 FAIL | 3 preflight / INCOMPLETE | 5 STUB (plumbing only) | 124 a cell timed out | other = the cell's rc.   Every cell its own process, SIGTERM-only timeouts; a non-zero rc STOPS the sequence (report, do not retry).
# Do not edit while it runs (fixes go in ti_ab_window_v2.sh).  TREE = the worktree, BUILT = the tree whose build / SFPI / JIT root is used (the D-443 / D-425 tree recipe).  TI_CACHE=<dir> reuses a warm TT_METAL_CACHE.
P=${P:-/home/ttuser/ssinghal/qwen4_program}; CH=${CH:-$P/bin/chips.sh}; TREE=${TREE:-/home/ttuser/ssinghal/wt/qwen4_wide_h2}; BUILT=${BUILT:-/home/ttuser/ssinghal/wt/qwen4_merged_build}
PY=${PY:-/home/ttuser/ssinghal/main/tt-metal/python_env/bin/python}; TASK=${TASK:-ka-ti}; MODE=${1:-all}
T=models/demos/blackhole/qwen4_35b_a3b; OUT=${OUT:-$P/dfl_ka/ti}; mkdir -p "$OUT"; LOG=$OUT/window_$(date -u +%m%d_%H%MZ)_$MODE.log
PLEN=${PLEN:-128}; NEW=${NEW:-256}; CONTEXT=${CONTEXT:-2048}; COUNT=${COUNT:-100}; IDLE=${IDLE:-4}; H=$T/tests/perf/gdn/ti_ab.py
say() { echo "$(date -u +%H:%M:%SZ) $*" | tee -a "$LOG"; }
[ -f "$TREE/$H" ] || { say "PREFLIGHT: $TREE/$H missing (wrong TREE?)"; exit 3; }
if [ "$MODE" = cmp ]; then
  for f in arm_a arm_b; do [ -s "$OUT/$f.json" ] || { say "PREFLIGHT: $OUT/$f.json missing"; exit 3; }; done
  C=""; [ -s "$OUT/arm_c.json" ] && C="--c $OUT/arm_c.json"
  $PY "$TREE/$H" compare --a "$OUT/arm_a.json" --b "$OUT/arm_b.json" $C --out "$OUT/verdict.json" | tee -a "$LOG"; exit ${PIPESTATUS[0]}
fi
case $MODE in a|b|c) TTL=70;; all) TTL=180;; *) say "usage: ti_ab_window.sh a|b|c|cmp|all"; exit 3;; esac
[ -n "${PROMPTS:-}" ] && [ -s "$PROMPTS" ] || { say "PREFLIGHT: PROMPTS=<json> missing (>= $COUNT token-id lists of >= $PLEN ids; the g0 sets have 16)"; exit 3; }
N=$($PY -c "import json;p=json.load(open('$PROMPTS'));print(sum(1 for x in p if len(x)>=$PLEN))") || exit 3
[ "$N" -ge "$COUNT" ] || { say "PREFLIGHT: only $N prompts of >= $PLEN ids in $PROMPTS (need $COUNT)"; exit 3; }
[ -d "$BUILT/build" ] || { say "PREFLIGHT: $BUILT has no build/ (BUILT is the built tree)"; exit 3; }
[ -z "$(git -C "$TREE" status --porcelain --untracked-files=no 2>/dev/null)" ] || say "WARN: $TREE has uncommitted changes"
$PY - <<PYEOF 2>&1 | tee -a "$LOG"
import sys; sys.path.insert(0, "$TREE")
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import gdn_step
print("kernel_real =", gdn_step.KERNEL_REAL)
PYEOF
L1=$(cut -d' ' -f1 /proc/loadavg); say "TI $MODE: tree=$TREE ($(git -C "$TREE" rev-parse --short HEAD 2>/dev/null)) built=$BUILT prompts=$PROMPTS count=$COUNT plen=$PLEN new=$NEW load1=$L1"
$CH acquire $TASK $TTL 0 1 2 3 | tee -a "$LOG"; [ "${PIPESTATUS[0]}" = 0 ] || { say "no claim"; exit 3; }
trap '$CH release $TASK | tee -a "$LOG"' EXIT
CACHE=""; [ -n "${TI_CACHE:-}" ] && CACHE="export TT_METAL_CACHE=$TI_CACHE;"
cell() { # cell <label> <timeout_s> <env assignments...> -- <python args...>
  local lab=$1 to=$2; shift 2; local envs=(); while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
  say "cell $lab (timeout ${to}s): ${envs[*]} -- $*"
  timeout -s TERM $to $CH run $TASK -- bash -c ". $P/b5/b5-model/p0/p0_tree_env_v1.sh $TREE $BUILT && cd $TREE && $CACHE env TT_METAL_OPERATION_TIMEOUT_SECONDS=120 ${envs[*]} taskset -c 0-3 $PY $*" 2>&1 \
    | grep -v -E "UMD|info +\|" | tee "$OUT/$lab.log" | grep -E '^\{"ev": "(batch|done)"|Error|error|Traceback|mismatch' | cut -c1-300 | tee -a "$LOG"
  local rc=${PIPESTATUS[0]}; say "cell $lab rc=$rc"; return $rc
}
COMMON="--prompts-file $PROMPTS --prompt-len $PLEN --count $COUNT --new-tokens $NEW --context $CONTEXT"
WIDE="QWEN4_WIDE=8 QWEN4_WIDE_WIDTHS=8 QWEN4_QSA_INDEX_K2=1 QWEN4_DFL_TAPS=1"
arm_a() { cell a 3600 -- $H run --arm A $COMMON --margins --out "$OUT/arm_a.json"; }
arm_b() { cell b 3600 $WIDE QWEN4_WIDE_GDN=chunk QWEN4_GDN_COMMIT_WIDE=1 QWEN4_GDN_DEPTH_OUT=1 -- $H run --arm B $COMMON --ref "$OUT/arm_a.json" --idle-probe $IDLE --out "$OUT/arm_b.json"; }
arm_c() { cell c 3600 $WIDE -- $H run --arm C $COMMON --ref "$OUT/arm_a.json" --out "$OUT/arm_c.json"; }
need_a() { [ -s "$OUT/arm_a.json" ] || { say "PREFLIGHT: $OUT/arm_a.json missing (run 'a' first)"; exit 3; }; }
case $MODE in
  a) arm_a || exit $?;;
  b) need_a; arm_b || exit $?;;
  c) need_a; arm_c || exit $?;;
  all) arm_a || exit $?; arm_b || exit $?; arm_c || exit $?;;
esac
[ "$MODE" = all ] || exit 0
C=""; [ -s "$OUT/arm_c.json" ] && C="--c $OUT/arm_c.json"
$PY "$TREE/$H" compare --a "$OUT/arm_a.json" --b "$OUT/arm_b.json" $C --out "$OUT/verdict.json" | tee -a "$LOG"; exit ${PIPESTATUS[0]}
