#!/bin/bash
# G1 chip window v3 (K-H, D-724): the HOST-FEED A/B.  NOT RUN by the builder; the coordinator schedules it.  4 chips (acquire kh-g1v3 ... 0 1 2 3), load1 <= 4.   (v1 g1_window.sh / v2 g1_window_v2.sh are frozen.)
#   bash g1_window_v3.sh            cells off, host, dev (QWEN4_WIDE_FEED): each = g1_run_v3.py (= g1_run_v2.py + the cross-feed token gate), widths 8 6 5 4; ~5 min each with a warm JIT cache (new ops in dev: a few small stock kernels)
#   env: TREE=<worktree> (default wt/qwen4_wide_h = serial-GDN stub; the CHUNK stub: TREE=/home/ttuser/ssinghal/wt/qwen4_wide_h3 GDN=chunk, K-A's committed chunk wiring merged with this branch), GDN=serial|chunk (exported as QWEN4_WIDE_GDN),
#        FEEDS="off host dev" (a subset, off first so the reference ids exist), PTAG=<name> (tag of the output files), KH_CACHE=<dir> (a warm TT_METAL_CACHE), FORCE=1 (run at load1 > 4), NEW=<new tokens, default 96>
# What it measures: the per-phase host time (host_phase_ms: ids, lane_pos, ple_rows, ple_taps, accept_masks, ...) and the loop wall of the three feeds, and the token identity:
#   1. the in-process gate of v2 inside every cell (zero-draft and oracle-corrupted runs of every width == the narrowest width's ids);
#   2. the CROSS-FEED gate: the reference ids of host / dev == those of off (the D-720 feed) -> {"ev": "feed_gate"}, rc 4 on a mismatch.
# Targets (the coordinator's): host phases at W = 8 <= 0.8 ms, slope <= 0.05 ms/row.  Model prediction (tests/perf/wide/host_feed_model.py): off 2.07 -> host 1.73 -> dev 0.85 ms at W = 8.
# exit: 0 tokens PASS (in-process + cross-feed) and no feed slower than off | 1 a feed is slower than off at some width (> 0.3 ms) | 3 preflight / no claim | 4 a token gate failed | 124 a cell timed out | other = the cell's rc
# A failing cell STOPS the sequence (report, do not retry).  Do not edit while it runs (fixes go in g1_window_v4.sh).
P=${P:-/home/ttuser/ssinghal/qwen4_program}; CH=${CH:-$P/bin/chips.sh}; TREE=${TREE:-/home/ttuser/ssinghal/wt/qwen4_wide_h}; BUILT=${BUILT:-/home/ttuser/ssinghal/wt/qwen4_merged_build}
PY=${PY:-/home/ttuser/ssinghal/main/tt-metal/python_env/bin/python}; TASK=kh-g1v3; GDN=${GDN:-serial}; FEEDS=${FEEDS:-off host dev}; NEW=${NEW:-96}
T=models/demos/blackhole/qwen4_35b_a3b; OUT=$P/dfl_kh/g1; mkdir -p "$OUT"; LOG=$OUT/window_v3_$(date -u +%m%d_%H%MZ)_$GDN.log
SFX=${PTAG:+_$PTAG}; TAG=${GDN}${SFX}; REFIDS=$OUT/feed_${TAG}_ref_v3.json
PROMPTS="--users 4 --prompt-len 16 --seed 0 --context 8192"; [ -n "${PROMPTS_FILE:-}" ] && PROMPTS="$PROMPTS --prompts-file $PROMPTS_FILE"
say() { echo "$(date -u +%H:%M:%SZ) $*" | tee -a "$LOG"; }
for f in tests/perf/wide/g1_run_v3.py ttnn/wide_feed.py ttnn/wide_feed_dev.py; do
  [ -f "$TREE/$T/$f" ] || { say "PREFLIGHT: $TREE/$T/$f missing (wrong TREE, or the tree has not merged the K-H host-feed branch ssinghal/qwen4-wide-hostfeed)"; exit 3; }
done
[ "$GDN" = chunk ] && ! grep -q "QWEN4_WIDE_GDN" "$TREE/$T/ttnn/mtp_wide.py" && { say "PREFLIGHT: GDN=chunk but $TREE has no K-A chunk wiring (QWEN4_WIDE_GDN not in mtp_wide.py)"; exit 3; }
[ -d "$BUILT/build" ] || { say "PREFLIGHT: $BUILT has no build/ (BUILT is the built tree)"; exit 3; }
[ -z "$(git -C "$TREE" status --porcelain --untracked-files=no 2>/dev/null)" ] || say "WARN: $TREE has uncommitted changes"
L1=$(cut -d' ' -f1 /proc/loadavg); say "G1 v3 feed A/B: tree=$TREE ($(git -C "$TREE" rev-parse --short HEAD 2>/dev/null)) built=$BUILT gdn=$GDN feeds='$FEEDS' load1=$L1"
if awk "BEGIN{exit !($L1 > 4)}" && [ "${FORCE:-0}" != 1 ]; then say "PREFLIGHT: load1 $L1 > 4 contaminates the timing (FORCE=1 to run anyway)"; exit 3; fi
$CH acquire $TASK 95 0 1 2 3 | tee -a "$LOG"; [ "${PIPESTATUS[0]}" = 0 ] || { say "no claim"; exit 3; }
trap '$CH release $TASK | tee -a "$LOG"' EXIT
CACHE=""; [ -n "${KH_CACHE:-}" ] && CACHE="export TT_METAL_CACHE=$KH_CACHE;"
cell() { # cell <label> <timeout_s> <env assignments...> -- <python args...>
  local lab=$1 to=$2; shift 2; local envs=(); while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
  say "cell $lab (timeout ${to}s): ${envs[*]} -- $*"
  timeout -s TERM $to $CH run $TASK -- bash -c ". $P/b5/b5-model/p0/p0_tree_env_v1.sh $TREE $BUILT && cd $TREE && $CACHE env TT_METAL_OPERATION_TIMEOUT_SECONDS=120 ${envs[*]} taskset -c 0-3 $PY $*" 2>&1 \
    | grep -v -E "UMD|info +\|" | tee "$OUT/${lab}_v3.log" | grep -E '^\{"ev": "(built|reference|info|width|cold_suspect|expected|slope|verdict|feed_ref|feed_gate)"|prefill|Error|error|Traceback|tokens' | cut -c1-420 | tee -a "$LOG"
  local rc=${PIPESTATUS[0]}; say "cell $lab rc=$rc"; return $rc
}
W="QWEN4_WIDE=8 QWEN4_WIDE_WIDTHS=4,5,6,8 QWEN4_QSA_INDEX_K2=1 QWEN4_DFL_TAPS=1 QWEN4_WIDE_GDN=$GDN"; G=$T/tests/perf/wide/g1_run_v3.py
FILES=""
for f in $FEEDS; do
  case $f in off|host|dev) ;; *) say "unknown feed '$f' (off|host|dev)"; exit 3;; esac
  JL=$OUT/feed_${TAG}_${f}_v3.jsonl; rm -f "$JL"
  if [ "$f" = off ]; then GATE="--tokens-out $REFIDS"; else [ -s "$REFIDS" ] || { say "STOP: no reference ids ($REFIDS): run the off cell first"; exit 3; }; GATE="--tokens-ref $REFIDS"; fi
  cell feed_${TAG}_$f 2400 $W QWEN4_WIDE_FEED=$f -- $G $PROMPTS --new-tokens $NEW --widths 8,6,5,4 $GATE --out "$JL"
  rc=$?; [ $rc -eq 0 ] || { say "STOP: feed=$f rc=$rc ($([ $rc -eq 4 ] && echo 'a token gate failed: in-process (a width / draft pattern changed the ids) or cross-feed (this feed emits other ids than off)' || echo 'cell failed'))"; exit $rc; }
  FILES="$FILES $f=$JL"
done
say "per-phase comparison:"; $PY $TREE/$T/tests/perf/wide/g1_run_v3.py --feed-compare $FILES | tee -a "$LOG"
exit ${PIPESTATUS[0]}
