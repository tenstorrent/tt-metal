#!/bin/bash
# G1 chip window v2 (K-H, D-723; v1 = g1_window.sh, frozen: its first run stopped at rc 4).  NOT RUN by the builder; the coordinator schedules it.  4 chips (acquire kh-g1 ... 0 1 2 3), load1 <= 4.
#   bash g1_window_v2.sh wide    the wide cells (~10 min with a warm JIT cache; the claim TTL is 95 min for a cold boot)
#   bash g1_window_v2.sh ref     INFORMATIONAL production references (decode_demo --mtp --ring; ~3 min each, each skipped when its file exists): prod levers (ref_tokens.json, already there) and prod with the stack
#                                levers off (QWEN4_MOE_STREAM=0 QWEN4_QSA_KSPLIT=0: the numerics the wide round actually runs) -> ref_ns_tokens.json
#   env: TREE=<worktree> (default wt/qwen4_wide_h; wt/qwen4_wide_h2 + GDN=chunk for the K-A re-run), GDN=serial|chunk (default serial; exported as QWEN4_WIDE_GDN, read by K-A's tree only),
#        PROMPTS_FILE=<json> (text prompts: peaked logits; PTAG=<name> then names the ref files ref_<name>_*.json), KH_CACHE=<dir> (a warm TT_METAL_CACHE), FORCE=1 (run at load1 > 4)
# What changed vs v1 (the coordinator's two findings; the v1 results are kept, v2 writes *_v2.* files):
#   1. the TOKEN GATE is in-process: at every width the zero-draft run AND the oracle-corrupted run (forced drafts, every advance 1 .. w) emit exactly the ids of the narrowest compiled width (W = 4, zero drafts, run
#      first).  The decode_demo references are only an informational first-token / first-mismatch check (`info` events), never the gate; `wide` no longer needs ref_tokens.json.
#   2. cold artifact: the PLE table is warmed at build (QWEN4_PLE_WARM, the production default) and the reference pass (all programs, W = 4 traces, every PLE row of the run) runs before any timed width;
#      `cold_suspect` flags a width > 10 % off the line of the others; `expected` gives the steady loop wall of every width from its own replay-only time + the host time of the other widths.
# Cells (each its own process, SIGTERM-only timeouts, a non-zero rc STOPS the sequence: report, do not retry; taskset 0-3 = the timing cores; JSON lines in $OUT/*_v2.jsonl):
#   base   g1_run_v2.py, QWEN4_WIDE=8 QWEN4_WIDE_WIDTHS=4,5,6,8 K2=1 TAPS=1, widths 8 6 5 4, + --ref-tokens of every ref file present (info)
#   gdn    the same with --ablate gdn (timing only: the serial GDN at ONE row; c_GDN = c(base) - c(gdn))     (only when >= 25 min of the 90 remain)
#   ple    the same with --ablate ple (timing only: the PLE at ONE call)                                       (only when >= 25 min remain)
#   split  g1_run.py --combine base gdn ple (QSA_C=<ms> from K-D's gd1 window when known)
# Gates: tokens (in-process).  Timing is a gate only with GDN=chunk (W = 8 <= 27.1 ms, 28.9 conditional, stop 31.7, W = 6 <= 23.6, W = 5 <= 21.9); with the serial stub the bands are informational (G1 STUB).
# exit: 0 G1 PASS / G1 STUB tokens PASS | 1 chunk run not pass | 2 chunk run STOP (W = 8 > 31.7 ms) | 3 preflight / no claim | 4 the token gate failed | 124 a cell timed out | other = the cell's rc
# Do not edit while it runs (fixes go in g1_window_v3.sh).
P=${P:-/home/ttuser/ssinghal/qwen4_program}; CH=${CH:-$P/bin/chips.sh}; TREE=${TREE:-/home/ttuser/ssinghal/wt/qwen4_wide_h}; BUILT=${BUILT:-/home/ttuser/ssinghal/wt/qwen4_merged_build}
PY=${PY:-/home/ttuser/ssinghal/main/tt-metal/python_env/bin/python}; TASK=kh-g1; MODE=${1:-wide}; GDN=${GDN:-serial}
T=models/demos/blackhole/qwen4_35b_a3b; OUT=$P/dfl_kh/g1; mkdir -p "$OUT"; LOG=$OUT/window_v2_$(date -u +%m%d_%H%MZ)_$MODE.log
SFX=${PTAG:+_$PTAG}; REF=$OUT/ref${SFX}_tokens.json; REFNS=$OUT/ref${SFX}_ns_tokens.json
PROMPTS="--users 4 --prompt-len 16 --seed 0 --context 8192"; [ -n "${PROMPTS_FILE:-}" ] && PROMPTS="$PROMPTS --prompts-file $PROMPTS_FILE"; NEW=96
say() { echo "$(date -u +%H:%M:%SZ) $*" | tee -a "$LOG"; }
[ -f "$TREE/$T/tests/perf/wide/g1_run_v2.py" ] || { say "PREFLIGHT: $TREE/$T/tests/perf/wide/g1_run_v2.py missing (wrong TREE, or the tree has not merged K-H v2)"; exit 3; }
[ -d "$BUILT/build" ] || { say "PREFLIGHT: $BUILT has no build/ (BUILT is the built tree)"; exit 3; }
[ -z "$(git -C "$TREE" status --porcelain --untracked-files=no 2>/dev/null)" ] || say "WARN: $TREE has uncommitted changes"
L1=$(cut -d' ' -f1 /proc/loadavg); say "G1 v2 $MODE: tree=$TREE ($(git -C "$TREE" rev-parse --short HEAD 2>/dev/null)) built=$BUILT gdn=$GDN load1=$L1"
if awk "BEGIN{exit !($L1 > 4)}" && [ "${FORCE:-0}" != 1 ]; then say "PREFLIGHT: load1 $L1 > 4 contaminates the timing (FORCE=1 to run anyway)"; exit 3; fi
case $MODE in ref) TTL=95;; wide) TTL=95;; *) say "usage: g1_window_v2.sh ref|wide"; exit 3;; esac
$CH acquire $TASK $TTL 0 1 2 3 | tee -a "$LOG"; [ "${PIPESTATUS[0]}" = 0 ] || { say "no claim"; exit 3; }
trap '$CH release $TASK | tee -a "$LOG"' EXIT
CACHE=""; [ -n "${KH_CACHE:-}" ] && CACHE="export TT_METAL_CACHE=$KH_CACHE;"
cell() { # cell <label> <timeout_s> <env assignments...> -- <python args...>
  local lab=$1 to=$2; shift 2; local envs=(); while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
  say "cell $lab (timeout ${to}s): ${envs[*]} -- $*"
  timeout -s TERM $to $CH run $TASK -- bash -c ". $P/b5/b5-model/p0/p0_tree_env_v1.sh $TREE $BUILT && cd $TREE && $CACHE env TT_METAL_OPERATION_TIMEOUT_SECONDS=120 ${envs[*]} taskset -c 0-3 $PY $*" 2>&1 \
    | grep -v -E "UMD|info +\|" | tee "$OUT/${lab}_v2.log" | grep -E '^\{"ev": "(built|reference|info|width|cold_suspect|expected|slope|verdict)"|prefill|Error|error|Traceback|tokens' | cut -c1-420 | tee -a "$LOG"
  local rc=${PIPESTATUS[0]}; say "cell $lab rc=$rc"; return $rc
}
if [ "$MODE" = ref ]; then
  if [ -s "$REF" ]; then say "ref tokens exist ($REF): skipped"; else
    cell ref 2400 -- $T/demo/decode_demo.py --ring --mtp --live 4 $PROMPTS --new-tokens $NEW --trace-mb 256 --tokens-out "$REF" --json "$OUT/ref${SFX}_v2.jsonl"
    rc=$?; [ $rc -eq 0 ] || { say "STOP: ref rc=$rc"; exit $rc; }; fi
  if [ -s "$REFNS" ]; then say "ref tokens exist ($REFNS): skipped"; else
    cell ref_ns 2400 QWEN4_MOE_STREAM=0 QWEN4_QSA_KSPLIT=0 -- $T/demo/decode_demo.py --ring --mtp --live 4 $PROMPTS --new-tokens $NEW --trace-mb 256 --tokens-out "$REFNS" --json "$OUT/ref${SFX}_ns_v2.jsonl"
    rc=$?; [ $rc -eq 0 ] || { say "STOP: ref_ns rc=$rc"; exit $rc; }; fi
  exit 0
fi
W="QWEN4_WIDE=8 QWEN4_WIDE_WIDTHS=4,5,6,8 QWEN4_QSA_INDEX_K2=1 QWEN4_DFL_TAPS=1 QWEN4_WIDE_GDN=$GDN"; G=$T/tests/perf/wide/g1_run_v2.py
RT=""; for f in "$REF" "$REFNS"; do [ -s "$f" ] && RT="$RT $f"; done; [ -n "$RT" ] && RT="--ref-tokens$RT"
rm -f "$OUT/base${SFX}_v2.jsonl" "$OUT/gdn${SFX}_v2.jsonl" "$OUT/ple${SFX}_v2.jsonl"
cell base${SFX} 4500 $W -- $G $PROMPTS --new-tokens $NEW --widths 8,6,5,4 $RT --out "$OUT/base${SFX}_v2.jsonl"
rc=$?; [ $rc -eq 0 ] || { say "STOP: base rc=$rc ($([ $rc -eq 4 ] && echo 'the in-process token gate failed: a width or a draft pattern changed the ids' || echo 'cell failed'))"; exit $rc; }
for ab in gdn ple; do
  left=$((5400 - SECONDS))
  if [ $left -lt 1500 ]; then say "skip $ab ablation: ${left}s of the window left (< 1500)"; continue; fi
  cell $ab${SFX} $((left > 1800 ? 1800 : left - 120)) $W -- $G $PROMPTS --new-tokens $NEW --widths 8,6,5,4 --ablate $ab --out "$OUT/$ab${SFX}_v2.jsonl"
  rc=$?; [ $rc -eq 0 ] || { say "STOP: $ab ablation rc=$rc"; exit $rc; }
done
say "split of c:"; $PY $TREE/$T/tests/perf/wide/g1_run_v2.py --combine "$OUT/base${SFX}_v2.jsonl" $(ls "$OUT/gdn${SFX}_v2.jsonl" "$OUT/ple${SFX}_v2.jsonl" 2>/dev/null) ${QSA_C:+--qsa-c $QSA_C} | tee -a "$LOG"
V=$(grep -h '"ev": "verdict"' "$OUT/base${SFX}_v2.jsonl" | python3 -c "import sys,json;[print(json.loads(l)['line']) for l in sys.stdin]" | tee -a "$LOG")
echo "$V"
echo "$V" | grep -qE "^G1 (PASS|STUB: tokens PASS)" && exit 0
echo "$V" | grep -q "^W=8 .*: STOP" && exit 2
exit 1
