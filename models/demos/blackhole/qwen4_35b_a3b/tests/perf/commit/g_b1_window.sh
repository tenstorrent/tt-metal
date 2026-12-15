#!/bin/bash
# G-B1 chip window (K-B1, D-718; DFLASH2_PLAN K-B): ONE chip, ~20 min once the JIT cache is warm (the first run of a new tree path JITs the two commit kernels + gdn_p3 helpers: allow +10 min).
# Host-only until you run it; do not edit while it runs (fixes go in g_b1_window_v2.sh).
#   bash g_b1_window.sh [CHIP]       default chip 1.  Prerequisite on the host: bash wide_sim_matrix.sh PASS (digests in qwen4_program/dfl_kb1/sim).
# Cells (every cell is its own process, SIGTERM only, op timeout 60 s; JSON lines in qwen4_program/dfl_kb1/logs/<label>.jsonl):
#   c1  W 2, B 4, 2 layers, --cross-k1 : wide program == the shipped k = 1 GdnCommit bit for bit at ADV in {1, 2} (+ both == reference_advance)        gate: every check ok
#   c2  W 3 4 5 6 8, B 4, 2 layers     : bit-exact vs reference_advance (every uniform ADV 0..W, random, typical mix, one lane, raw words with garbage)  gate: every check ok, == the sim digests
#   c3  W 4, B 8, 2 layers + W 8 pending mode                                                                                                          gate: every check ok
#   c4  W 2 4 5 6 8, B 4, 30 layers, --time-only : commit trace us (typical mix / all-reject = every lane copies state / all-accept = ring only) and the slope between widths
#         gate G-B1:   W = 8 typical-mix trace <= 600 us (STOP > 900 us);   slope <= 30 us per extra row
#   c5  W 8 pending, B 4, 30 layers, --time-only : the ring-only commit (V2 pending records): informational (expected ~100-150 us)
# exit: 0 PASS | 1 OVER (600-900 us or slope > 30: report, no stop) | 2 STOP (> 900 us) | 3 preflight / no claim | 4 a bit-exact cell failed
P=/home/ttuser/ssinghal/qwen4_program; CH=$P/bin/chips.sh; TREE=${TREE:-/home/ttuser/ssinghal/wt/qwen4_wide_b}; CHIP=${1:-1}; TASK=gb1
T=models/demos/blackhole/qwen4_35b_a3b/tests/perf/commit; PY=${PY:-/home/ttuser/ssinghal/main/tt-metal/python_env/bin/python}
TS=$(date -u +%m%d_%H%MZ); OUT=$P/dfl_kb1; mkdir -p "$OUT/logs" "$OUT/window"; LOG=$OUT/window/g_b1_$TS.log
say() { echo "$(date -u +%H:%M:%SZ) $*" | tee -a "$LOG"; }
[ -f "$TREE/$T/wide_smoke.py" ] || { say "PREFLIGHT: $TREE/$T/wide_smoke.py missing (wrong TREE?)"; exit 3; }
[ -f "$OUT/sim/digests_w8.json" ] || say "WARN: no sim digests (run wide_sim_matrix.sh first); the digest comparison is skipped"
say "G-B1: tree=$TREE ($(git -C "$TREE" rev-parse --short HEAD 2>/dev/null)) chip=$CHIP load1=$(cut -d' ' -f1 /proc/loadavg)"
[ -z "$(git -C "$TREE" status --porcelain --untracked-files=no 2>/dev/null)" ] || say "WARN: $TREE has uncommitted changes"
$CH acquire $TASK 60 $CHIP | tee -a "$LOG"; [ "${PIPESTATUS[0]}" = 0 ] || { say "no claim"; exit 3; }
trap '$CH release $TASK | tee -a "$LOG"' EXIT
cell() { # cell <label> <timeout_s> <smoke args...>
  lab=$1; to=$2; shift 2
  say "cell $lab: $*"
  timeout -s TERM $to $CH run $TASK -- bash -c ". $P/b5/b5-model/p0/p0_tree_env_v1.sh $TREE /home/ttuser/ssinghal/wt/qwen4_merged_build && cd $TREE && TT_METAL_OPERATION_TIMEOUT_SECONDS=60 taskset -c 0-3 $PY $T/wide_smoke.py --label kb1_chip_$lab $*" 2>&1 | grep -v -E "UMD|info +\|" | grep -E '"ev": "(check|slope|gate|time|W_done)"|Error|error' | cut -c1-220 | tee -a "$LOG"
  return ${PIPESTATUS[0]}
}
bad=0
d() { [ -f "$OUT/sim/digests_$1.json" ] && echo "--digests $OUT/sim/digests_$1.json"; }
cell c1 600 --W 2 --rows 4 --layers 2 --cross-k1 $(d w2_k1) || bad=1
cell c2 1200 --W 3 4 5 6 8 --rows 4 --layers 2 || bad=1
cell c3a 600 --W 4 --rows 8 --layers 2 $(d b8_w4) || bad=1
cell c3b 600 --W 8 --rows 4 --layers 2 --mode pending $(d w8_pending) || bad=1
[ $bad = 0 ] && ! grep -q '"ok": false' $OUT/logs/kb1_chip_c*.jsonl 2>/dev/null || { say "G-B1 bit-exact cell FAILED (see $OUT/logs/kb1_chip_c*.jsonl)"; exit 4; }
cell c4 900 --W 2 4 5 6 8 --rows 4 --layers 30 --time-only --secs 4
cell c5 600 --W 8 --rows 4 --layers 30 --time-only --mode pending --secs 4
# gate evaluation from the c4 log
G=$(grep '"ev": "gate"' $OUT/logs/kb1_chip_c4.jsonl | tail -n 1)
[ -n "$G" ] || { say "no gate line (c4 did not finish)"; exit 3; }
say "gate line: $G"
us=$(echo "$G" | sed -n 's/.*"alpha_typ_us": \([0-9.]*\).*/\1/p')
sl=$(grep '"ev": "slope"' $OUT/logs/kb1_chip_c4.jsonl | grep '"what": "alpha_typ"' | tail -n 1 | sed -n 's/.*"slope_us_per_row": \([-0-9.]*\).*/\1/p')
say "W = 8 typical-mix commit trace ${us} us (pass 600, stop 900); slope ${sl} us per extra row (gate 30)"
awk -v u="$us" 'BEGIN{exit !(u>900)}' && { say "G-B1 STOP"; exit 2; }
awk -v u="$us" -v s="$sl" 'BEGIN{exit !(u>600 || s>30)}' && { say "G-B1 OVER (report; no stop)"; exit 1; }
say "G-B1 PASS"; exit 0
