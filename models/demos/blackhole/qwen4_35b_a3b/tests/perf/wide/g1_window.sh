#!/bin/bash
# G1 chip window (K-H, D-720; DFLASH2_PLAN section 9): the B = 4 W-row verify round WITHOUT a drafter on the real 1x4 ring.  NOT RUN by the builder; the coordinator schedules it (W-B0 holds the chips until ~13:00Z).
#   bash g1_window.sh ref      production W = 2 reference tokens (decode_demo --mtp --ring, B = 4, same prompts): <= 40 min, 4 chips; skipped when $OUT/ref_tokens.json exists
#   bash g1_window.sh wide     the wide cells: <= 90 min, 4 chips (acquire kh-g1 90 0 1 2 3); needs ref_tokens.json (NOREF=1: timing only, NO token gate)
#   (from any directory; TREE = the K-H worktree, BUILT = the tree whose build / SFPI / JIT root is used: the D-443 / D-425 tree recipe, the worktree has no build artifacts)
# Cells (every cell its own process, SIGTERM-only timeouts, a non-zero rc STOPS the sequence: report, do not retry; taskset 0-3 = the timing cores; JSON lines in $OUT/*.jsonl):
#   ref    decode_demo --mtp --ring --users 4 --live 4 --tokens-out ref_tokens.json        (production path, QWEN4_WIDE unset: byte-identical code)
#   base   g1_run.py, QWEN4_WIDE=8 QWEN4_WIDE_WIDTHS=4,5,6,8 K2=1 TAPS=1, widths 8 6 5 4: per width zero-draft + oracle-corrupted runs (tokens == ref), loop wall, replay-only round / commit / stages, width slope c
#            gate: W = 8 <= 27.1 ms wall (28.9 conditional, STOP > 31.7), W = 6 <= 23.6, W = 5 <= 21.9, tokens bit-equal at every width in both runs
#   gdn    the same with --ablate gdn (timing only: the serial GDN at ONE row)        c_GDN = c(base) - c(gdn)      (only when >= 25 min of the 90 remain)
#   ple    the same with --ablate ple (timing only: the PLE at ONE call)              c_PLE = c(base) - c(ple)      (only when >= 25 min remain)
#   split  g1_run.py --combine base gdn ple: c into the section-9 terms (MoE by difference; --qsa-c from K-D's gd1 window when known: QSA_C=<ms>)
# exit: 0 G1 PASS | 1 not pass (band OVER / CONDITIONAL, report) | 2 STOP (W = 8 > 31.7 ms) | 3 preflight / no claim | 4 a token check failed | 124 a cell timed out | other = the cell's rc
# Do not edit while it runs (fixes go in g1_window_v2.sh).  KH_CACHE=<dir> reuses a warm TT_METAL_CACHE (the JIT cache is keyed by source + args, so a sibling task's cache is safe when that task is NOT running).
P=${P:-/home/ttuser/ssinghal/qwen4_program}; CH=${CH:-$P/bin/chips.sh}; TREE=${TREE:-/home/ttuser/ssinghal/wt/qwen4_wide_h}; BUILT=${BUILT:-/home/ttuser/ssinghal/wt/qwen4_merged_build}
PY=${PY:-/home/ttuser/ssinghal/main/tt-metal/python_env/bin/python}; TASK=kh-g1; MODE=${1:-wide}
T=models/demos/blackhole/qwen4_35b_a3b; OUT=$P/dfl_kh/g1; mkdir -p "$OUT"; LOG=$OUT/window_$(date -u +%m%d_%H%MZ)_$MODE.log
REF=$OUT/ref_tokens.json; PROMPTS="--users 4 --prompt-len 16 --seed 0 --context 8192"; NEW=96
say() { echo "$(date -u +%H:%M:%SZ) $*" | tee -a "$LOG"; }
[ -f "$TREE/$T/tests/perf/wide/g1_run.py" ] || { say "PREFLIGHT: $TREE/$T/tests/perf/wide/g1_run.py missing (wrong TREE?)"; exit 3; }
[ -d "$BUILT/build" ] || { say "PREFLIGHT: $BUILT has no build/ (BUILT is the built tree)"; exit 3; }
[ -z "$(git -C "$TREE" status --porcelain --untracked-files=no 2>/dev/null)" ] || say "WARN: $TREE has uncommitted changes"
L1=$(cut -d' ' -f1 /proc/loadavg); say "G1 $MODE: tree=$TREE ($(git -C "$TREE" rev-parse --short HEAD 2>/dev/null)) built=$BUILT load1=$L1"
if awk "BEGIN{exit !($L1 > 4)}" && [ "${FORCE:-0}" != 1 ]; then say "PREFLIGHT: load1 $L1 > 4 contaminates the timing (FORCE=1 to run anyway)"; exit 3; fi
case $MODE in ref) TTL=45;; wide) TTL=95;; *) say "usage: g1_window.sh ref|wide"; exit 3;; esac
if [ "$MODE" = ref ] && [ -s "$REF" ]; then say "ref tokens exist ($REF): nothing to do"; exit 0; fi
if [ "$MODE" = wide ] && [ ! -s "$REF" ] && [ "${NOREF:-0}" != 1 ]; then say "PREFLIGHT: no $REF (run 'g1_window.sh ref' first, or NOREF=1 for timing only)"; exit 3; fi
$CH acquire $TASK $TTL 0 1 2 3 | tee -a "$LOG"; [ "${PIPESTATUS[0]}" = 0 ] || { say "no claim"; exit 3; }
trap '$CH release $TASK | tee -a "$LOG"' EXIT
CACHE=""; [ -n "${KH_CACHE:-}" ] && CACHE="export TT_METAL_CACHE=$KH_CACHE;"
cell() { # cell <label> <timeout_s> <env assignments...> -- <python args...>
  local lab=$1 to=$2; shift 2; local envs=(); while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
  say "cell $lab (timeout ${to}s): ${envs[*]} -- $*"
  timeout -s TERM $to $CH run $TASK -- bash -c ". $P/b5/b5-model/p0/p0_tree_env_v1.sh $TREE $BUILT && cd $TREE && $CACHE env TT_METAL_OPERATION_TIMEOUT_SECONDS=120 ${envs[*]} taskset -c 0-3 $PY $*" 2>&1 \
    | grep -v -E "UMD|info +\|" | tee "$OUT/$lab.log" | grep -E '^\{"ev": "(built|width|slope|verdict)"|prefill|Error|error|Traceback|tokens' | cut -c1-400 | tee -a "$LOG"
  local rc=${PIPESTATUS[0]}; say "cell $lab rc=$rc"; return $rc
}
if [ "$MODE" = ref ]; then
  cell ref 2400 -- $T/demo/decode_demo.py --ring --mtp --live 4 $PROMPTS --new-tokens $NEW --trace-mb 256 --tokens-out "$REF" --json "$OUT/ref.jsonl"
  rc=$?; [ $rc -eq 0 ] || { say "STOP: ref rc=$rc"; exit $rc; }
  say "ref tokens: $(python3 -c "import json;r=json.load(open('$REF'));print(len(r),'users x',min(map(len,r)),'ids')")"; exit 0
fi
W="QWEN4_WIDE=8 QWEN4_WIDE_WIDTHS=4,5,6,8 QWEN4_QSA_INDEX_K2=1 QWEN4_DFL_TAPS=1"; G=$T/tests/perf/wide/g1_run.py
RT=""; [ -s "$REF" ] && RT="--ref-tokens $REF"
rm -f "$OUT/base.jsonl" "$OUT/gdn.jsonl" "$OUT/ple.jsonl"
cell base 4500 $W -- $G $PROMPTS --new-tokens $NEW --widths 8,6,5,4 $RT --out "$OUT/base.jsonl"
rc=$?; [ $rc -eq 0 ] || { say "STOP: base rc=$rc ($([ $rc -eq 4 ] && echo 'a token check failed: tokens are NOT bit-equal, timing below is not a pass' || echo 'cell failed'))"; [ $rc -eq 4 ] && exit 4; exit $rc; }
for ab in gdn ple; do
  left=$((5400 - SECONDS))
  if [ $left -lt 1500 ]; then say "skip $ab ablation: ${left}s of the window left (< 1500)"; continue; fi
  cell $ab $((left > 1800 ? 1800 : left - 120)) $W -- $G $PROMPTS --new-tokens $NEW --widths 8,6,5,4 --ablate $ab --out "$OUT/$ab.jsonl"
  rc=$?; [ $rc -eq 0 ] || { say "STOP: $ab ablation rc=$rc"; exit $rc; }
done
say "split of c:"; $PY $TREE/$T/tests/perf/wide/g1_run.py --combine "$OUT"/base.jsonl $(ls "$OUT"/gdn.jsonl "$OUT"/ple.jsonl 2>/dev/null) ${QSA_C:+--qsa-c $QSA_C} | tee -a "$LOG"
V=$(grep -h '"ev": "verdict"' "$OUT/base.jsonl" | python3 -c "import sys,json;[print(json.loads(l)['line']) for l in sys.stdin]" | tee -a "$LOG")
echo "$V"
echo "$V" | grep -q "^G1 PASS" && exit 0
echo "$V" | grep -q "^W=8 .*: STOP" && exit 2
exit 1
