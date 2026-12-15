#!/bin/bash
# K-A chunked-in-model FIRST window (D-722; DFLASH2_PLAN section 10): the B = 4 W-row verify round of K-H's G1 runner with QWEN4_WIDE_GDN=chunk (the census stub inside the model, K-B1's PENDING commit, V2 pending records) against the
# serial gdn_step round, ONE claim, same prompts, TIMING ONLY (the stub's tokens are not the serial path's: QWEN4_WIDE_TIMING_ONLY=1, no --ref-tokens, no token gate).  NOT RUN by the builder; the coordinator schedules it after G1.
#   bash ka_wide_chunk_window.sh        <= 75 min, 4 chips (acquire ka-wc 80 0 1 2 3)
# Cells (each its own process, SIGTERM-only timeouts, a non-zero rc STOPS the sequence):
#   serial   g1_run.py QWEN4_WIDE=8 WIDTHS 8,6,5,4 K2=1 TAPS=1 (the production lever table: OUTLINE 2, DEPTH_OUT 3), --no-mixed: loop wall / replay-only round / commit per width, width slope c     (the G1 'base' cell without the token gate)
#   chunk    the same + QWEN4_WIDE_GDN=chunk QWEN4_GDN_COMMIT_WIDE=1 QWEN4_WIDE_TIMING_ONLY=1 + the stub's contract set explicitly (DEPTH_OUT 1, OUTLINE 1, TAPS_PACKED 1, CHUNK_OPT 127, F1)
# Report: per width the loop wall / replay-only round of both cells and the slope c; the GDN share of the round = (serial - chunk) at the same width.  The model's prediction [E] (KA_DESIGN.md sections 3 / 12 / 13): at B = 4, W = 8,
# 30 GDN layers, serial = W launches per layer at t1 = 65.9 us [M] = ~15.8 ms per round (slope ~2.0 ms per extra row), chunked = 1 launch at t8 = 81 .. 84 us [M, stub] = ~2.4 .. 2.5 ms (slope 2.5 us/row/layer = 0.074 ms per extra row [M]); the
# stub's tokens are garbage: never quote a tok/s from this window.
# Do not edit while it runs (fixes go in ka_wide_chunk_window_v2.sh).  TREE = wt/qwen4_wide_h2, BUILT = the tree whose build / SFPI / JIT root is used.  KA_CACHE=<dir> reuses a warm TT_METAL_CACHE (NOT shared between the two cells: the kernel defines differ).
P=${P:-/home/ttuser/ssinghal/qwen4_program}; CH=${CH:-$P/bin/chips.sh}; TREE=${TREE:-/home/ttuser/ssinghal/wt/qwen4_wide_h2}; BUILT=${BUILT:-/home/ttuser/ssinghal/wt/qwen4_merged_build}
PY=${PY:-/home/ttuser/ssinghal/main/tt-metal/python_env/bin/python}; TASK=ka-wc
T=models/demos/blackhole/qwen4_35b_a3b; OUT=${OUT:-$P/dfl_ka/wc}; mkdir -p "$OUT"; LOG=$OUT/window_$(date -u +%m%d_%H%MZ).log
PROMPTS="--users 4 --prompt-len 16 --seed 0 --context 8192"; NEW=${NEW:-96}; G=$T/tests/perf/wide/g1_run.py
say() { echo "$(date -u +%H:%M:%SZ) $*" | tee -a "$LOG"; }
[ -f "$TREE/$G" ] || { say "PREFLIGHT: $TREE/$G missing (wrong TREE?)"; exit 3; }
[ -d "$BUILT/build" ] || { say "PREFLIGHT: $BUILT has no build/ (BUILT is the built tree)"; exit 3; }
[ -z "$(git -C "$TREE" status --porcelain --untracked-files=no 2>/dev/null)" ] || say "WARN: $TREE has uncommitted changes"
L1=$(cut -d' ' -f1 /proc/loadavg); say "K-A wide chunk window: tree=$TREE ($(git -C "$TREE" rev-parse --short HEAD 2>/dev/null)) built=$BUILT load1=$L1"
if awk "BEGIN{exit !($L1 > 4)}" && [ "${FORCE:-0}" != 1 ]; then say "PREFLIGHT: load1 $L1 > 4 contaminates the timing (FORCE=1 to run anyway)"; exit 3; fi
$CH acquire $TASK 80 0 1 2 3 | tee -a "$LOG"; [ "${PIPESTATUS[0]}" = 0 ] || { say "no claim"; exit 3; }
trap '$CH release $TASK | tee -a "$LOG"' EXIT
cell() { # cell <label> <timeout_s> <env assignments...> -- <python args...>
  local lab=$1 to=$2; shift 2; local envs=(); while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
  local cache=""; [ -n "${KA_CACHE:-}" ] && cache="export TT_METAL_CACHE=$KA_CACHE/$lab;"
  say "cell $lab (timeout ${to}s): ${envs[*]} -- $*"
  timeout -s TERM $to $CH run $TASK -- bash -c ". $P/b5/b5-model/p0/p0_tree_env_v1.sh $TREE $BUILT && cd $TREE && $cache env TT_METAL_OPERATION_TIMEOUT_SECONDS=120 ${envs[*]} taskset -c 0-3 $PY $*" 2>&1 \
    | grep -v -E "UMD|info +\|" | tee "$OUT/$lab.log" | grep -E '^\{"ev": "(built|width|slope)"|wide_gdn_chunk|Error|error|Traceback' | cut -c1-400 | tee -a "$LOG"
  local rc=${PIPESTATUS[0]}; say "cell $lab rc=$rc"; return $rc
}
W="QWEN4_WIDE=8 QWEN4_WIDE_WIDTHS=4,5,6,8 QWEN4_QSA_INDEX_K2=1 QWEN4_DFL_TAPS=1"
rm -f "$OUT/serial.jsonl" "$OUT/chunk.jsonl"
cell serial 2400 $W -- $G $PROMPTS --new-tokens $NEW --widths 8,6,5,4 --no-mixed --out "$OUT/serial.jsonl"
rc=$?; [ $rc -eq 0 ] || { say "STOP: serial rc=$rc"; exit $rc; }
cell chunk 2400 $W QWEN4_WIDE_GDN=chunk QWEN4_GDN_COMMIT_WIDE=1 QWEN4_WIDE_TIMING_ONLY=1 QWEN4_GDN_DEPTH_OUT=1 QWEN4_GDN_DEPTH_IN_ITEMS=1 QWEN4_GDN_TAPS_PACKED=1 QWEN4_GDN_OUTLINE=1 QWEN4_GDN_CHUNK_OPT=127 QWEN4_GDN_FILL_UNROLL=1 -- $G $PROMPTS --new-tokens $NEW --widths 8,6,5,4 --no-mixed --out "$OUT/chunk.jsonl"
rc=$?; [ $rc -eq 0 ] || { say "STOP: chunk rc=$rc"; exit $rc; }
$PY - "$OUT/serial.jsonl" "$OUT/chunk.jsonl" <<'PYEOF' | tee -a "$LOG"
import json, sys
def cells(p):
    w, s = {}, None
    for line in open(p):
        r = json.loads(line)
        if r.get("ev") == "width": w[r["width"]] = r
        if r.get("ev") == "slope": s = r["ms_per_extra_row"]
    return w, s
(sw, ss), (cw, cs) = cells(sys.argv[1]), cells(sys.argv[2])
print("K-A chunked-in-model, TIMING ONLY (stub tokens are garbage): serial vs chunk")
print("W   serial loop ms  chunk loop ms  delta   | replay-only round+commit ms serial / chunk")
for w in sorted(sw, reverse=True):
    if w in cw:
        a, b = sw[w], cw[w]
        print(f"{w}   {a['loop_ms']:>8}        {b['loop_ms']:>8}       {b['loop_ms'] - a['loop_ms']:+.3f}  | {a.get('replay_total_ms')} / {b.get('replay_total_ms')}")
print("slope c (ms per extra row):", "serial", ss, "chunk", cs)
PYEOF
exit 0
