#!/bin/bash
# G1 chip window v4 (K-H, D-727): the HOST-FEED A/B with the REAL chunked kernel.  NOT RUN by the builder; the coordinator schedules it.  4 chips (acquire kh-g1v4 ... 0 1 2 3), load1 <= 4.   (v1 / v2 / v3 are frozen.)
#   bash g1_window_v4.sh            cells off, host, dev (QWEN4_WIDE_FEED): each = g1_run_v4.py, widths 8 6 5 4; ~6 min each with a warm JIT cache
#   TREE=/home/ttuser/ssinghal/wt/qwen4_wide_h4 FEEDS="off host dev" bash $TREE/models/demos/blackhole/qwen4_35b_a3b/tests/perf/wide/g1_window_v4.sh
#   env: TREE (default wt/qwen4_wide_h4 = the K-H feed + K-A's real chunk kernel), GDN=chunk|serial (default chunk; exported as QWEN4_WIDE_GDN; chunk also exports the chunk contract env unless already set),
#        FEEDS="off host dev" (off first: it writes the reference ids), PTAG=<name>, KH_CACHE=<dir> (warm TT_METAL_CACHE), NEW=<new tokens, 96>, FORCE=1 (start at load1 > 4),
#        PROMPTS_FILE=<json> (default g0/ti_prompts_v1.json: REAL text, the first 4 prompts = 4 x 64 ids; PROMPTS_FILE=random: random ids, PLEN 16) PLEN=<prompt ids, 64 | 16>,
#        XENV="A=1 B=0" (extra env assignments of every cell, after the window's own: the 1 ms-quantum A/B cells, see below), TIME_CPUS=0-3 (taskset of a cell; the CPU rule), LOAD_MAX=4.5 (a cell with a load1 sample above it is CONTAMINATED), RERUN=1 (rerun a contaminated cell once, after load1 <= 4 for up to QUIET_WAIT=600 s), REPEAT=1|0
# Gates (g1_run_v4.py):  STRICT = the same-width REPEAT ids (a second zero-draft run per width) and the CROSS-FEED ids (host / dev == off at every width, zero-draft and oracle-corrupted); with GDN=serial also v2's cross-width gate.
#   INFORMATIONAL (GDN=chunk) = the cross-width agreement (fraction + first mismatch per user): the real kernel's numerics differ per chunk width.  The token verdict of the kernel itself is K-A's TI (real text).
# Diagnostics per width: load (load1 every 5 s), grid / sched (is the 1 ms quantum of the loop wall a scheduler tick? run-queue delay of our threads), replay at table n = 0 / 1 / w (replay_pin: n1 - n0 = one pending record, the real round replays up to 8 per lane).
# The 1 ms quantum of the loop wall (the medians sit on 17.002 / 18.998 / 19.956 / 21.98: tick-aligned): read grid.frac (0.2 = none, ~1 = quantized) and sched.delay_ms of FEEDS=off, then the three one-cell A/Bs (each ~6 min, FEEDS=off):
#   XENV="QWEN4_V2_ASYNC_READ=0"                  the verdict read is a blocking cv wait (the main thread sleeps) instead of ttnn.event_synchronize (a pure spin that can hold the core the completion reader needs)
#   TIME_CPUS=0-7  (needs the coordinator's OK)   more cores than our spinning threads (main, completion reader, 4 per-device pool workers)
#   XENV="TT_METAL_OPERATION_TIMEOUT_SECONDS=0"   the completion wait without its sched_yield() loop (the window sets 120 s as a hang guard: the outer timeout still holds)
# Load guard: load1 is sampled every 5 s during each cell ($OUT/<cell>_v4.load); a sample > LOAD_MAX marks the cell contaminated; a contaminated cell that passed is rerun ONCE (the first attempt is kept as <cell>_try1).
#   The final record of every cell is {"ev": "contamination", ...} in its jsonl; the comparison exits 5 when a final cell is still contaminated (and nothing else failed).
# exit: 0 PASS | 1 a feed is slower than off (host phases > +0.2 ms) | 3 preflight / no claim | 4 a strict gate failed | 5 timing contaminated after the rerun | 124 a cell timed out | other = the cell's rc
# A failing cell STOPS the sequence (report, do not retry).  Do not edit while it runs (fixes go in g1_window_v5.sh).
P=${P:-/home/ttuser/ssinghal/qwen4_program}; CH=${CH:-$P/bin/chips.sh}; TREE=${TREE:-/home/ttuser/ssinghal/wt/qwen4_wide_h4}; BUILT=${BUILT:-/home/ttuser/ssinghal/wt/qwen4_merged_build}
PY=${PY:-/home/ttuser/ssinghal/main/tt-metal/python_env/bin/python}; TASK=kh-g1v4; GDN=${GDN:-chunk}; FEEDS=${FEEDS:-off host dev}; NEW=${NEW:-96}
TIME_CPUS=${TIME_CPUS:-0-3}; LOAD_MAX=${LOAD_MAX:-4.5}; RERUN=${RERUN:-1}; QUIET_WAIT=${QUIET_WAIT:-600}; REPEAT=${REPEAT:-$([ "$GDN" = chunk ] && echo 1 || echo 0)}
T=models/demos/blackhole/qwen4_35b_a3b; OUT=$P/dfl_kh/g1; mkdir -p "$OUT"; LOG=$OUT/window_v4_$(date -u +%m%d_%H%MZ)_$GDN.log
SFX=${PTAG:+_$PTAG}; TAG=${GDN}${SFX}; REFIDS=$OUT/feed_${TAG}_ref_v4.json
say() { echo "$(date -u +%H:%M:%SZ) $*" | tee -a "$LOG"; }
# prompts: real text by default (the first quartet of the TI set: 4 x 64 ids); an explicit PROMPTS_FILE that is missing is an error, the default missing falls back to random ids
PF=${PROMPTS_FILE-$P/g0/ti_prompts_v1.json}
if [ "$PF" = random ] || { [ -z "${PROMPTS_FILE:-}" ] && [ ! -s "$PF" ]; }; then PF=""; PLEN=${PLEN:-16}; else PLEN=${PLEN:-64}; fi
PROMPTS="--users 4 --prompt-len $PLEN --seed 0 --context 8192"; [ -n "$PF" ] && PROMPTS="$PROMPTS --prompts-file $PF"
if [ -n "$PF" ]; then
  [ -s "$PF" ] || { say "PREFLIGHT: PROMPTS_FILE $PF missing"; exit 3; }
  $PY -c "import json,sys;p=json.load(open('$PF'))[:4];sys.exit(0 if len(p)==4 and all(isinstance(x,list) and len(x)>=$PLEN for x in p) else 1)" || { say "PREFLIGHT: the first 4 prompts of $PF are not token-id lists of >= $PLEN ids (text prompts: a plain list of strings is tokenized by decode_demo and must be >= $PLEN ids too: pass id lists)"; exit 3; }
fi
for f in tests/perf/wide/g1_run_v4.py ttnn/wide_feed.py ttnn/wide_feed_dev.py; do
  [ -f "$TREE/$T/$f" ] || { say "PREFLIGHT: $TREE/$T/$f missing (wrong TREE, or the tree has not merged the K-H host-feed branch ssinghal/qwen4-wide-hostfeed-v4)"; exit 3; }
done
if [ "$GDN" = chunk ]; then
  grep -q "QWEN4_WIDE_GDN" "$TREE/$T/ttnn/mtp_wide.py" && grep -q "QWEN4_GDN_CHUNK_REAL" "$TREE/$T/ttnn/dfl/chunk_plan.py" || { say "PREFLIGHT: GDN=chunk but $TREE has no K-A chunk wiring / real kernel (QWEN4_WIDE_GDN in mtp_wide.py, QWEN4_GDN_CHUNK_REAL in dfl/chunk_plan.py)"; exit 3; }
  # the chunk contract env (as K-A's ka_wide_chunk_window.sh chunk cell minus TIMING_ONLY, and the coordinator's queue_g1v3d.sh); anything already exported wins
  export QWEN4_GDN_COMMIT_WIDE=${QWEN4_GDN_COMMIT_WIDE:-1} QWEN4_GDN_DEPTH_OUT=${QWEN4_GDN_DEPTH_OUT:-1} QWEN4_GDN_DEPTH_IN_ITEMS=${QWEN4_GDN_DEPTH_IN_ITEMS:-1} QWEN4_GDN_TAPS_PACKED=${QWEN4_GDN_TAPS_PACKED:-1}
  export QWEN4_GDN_OUTLINE=${QWEN4_GDN_OUTLINE:-1} QWEN4_GDN_CHUNK_OPT=${QWEN4_GDN_CHUNK_OPT:-127} QWEN4_GDN_FILL_UNROLL=${QWEN4_GDN_FILL_UNROLL:-1}
fi
[ -d "$BUILT/build" ] || { say "PREFLIGHT: $BUILT has no build/ (BUILT is the built tree)"; exit 3; }
[ -z "$(git -C "$TREE" status --porcelain --untracked-files=no 2>/dev/null)" ] || say "WARN: $TREE has uncommitted changes"
load1() { cut -d' ' -f1 /proc/loadavg; }
over() { awk "BEGIN{exit !($1 > $2)}"; }   # over <a> <b>: a > b
L1=$(load1); say "G1 v4 feed A/B: tree=$TREE ($(git -C "$TREE" rev-parse --short HEAD 2>/dev/null)) built=$BUILT gdn=$GDN feeds='$FEEDS' prompts=${PF:-random} plen=$PLEN cpus=$TIME_CPUS repeat=$REPEAT load1=$L1"
if over $L1 4 && [ "${FORCE:-0}" != 1 ]; then say "PREFLIGHT: load1 $L1 > 4 contaminates the timing (FORCE=1 to run anyway)"; exit 3; fi
$CH acquire $TASK 120 0 1 2 3 | tee -a "$LOG"; [ "${PIPESTATUS[0]}" = 0 ] || { say "no claim"; exit 3; }
trap '$CH release $TASK | tee -a "$LOG"' EXIT
CACHE=""; [ -n "${KH_CACHE:-}" ] && CACHE="export TT_METAL_CACHE=$KH_CACHE;"
RC=0; MAXL=0
run_once() { # run_once <label> <timeout_s> <envs...> -- <python args...>: one attempt; RC = the cell's rc, MAXL = the largest load1 sample (every 5 s) while it ran
  local lab=$1 to=$2; shift 2; local envs=(); while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
  local lf="$OUT/${lab}_v4.load"; : > "$lf"
  ( while :; do echo "$(date +%s) $(load1)" >> "$lf"; sleep 5; done ) & local sp=$!
  say "cell $lab (timeout ${to}s): ${envs[*]} ${XENV:-} -- $*"
  timeout -s TERM $to $CH run $TASK -- bash -c ". $P/b5/b5-model/p0/p0_tree_env_v1.sh $TREE $BUILT && cd $TREE && $CACHE env TT_METAL_OPERATION_TIMEOUT_SECONDS=120 ${envs[*]} ${XENV:-} taskset -c $TIME_CPUS $PY $*" 2>&1 \
    | grep -v -E "UMD|info +\|" | tee "$OUT/${lab}_v4.log" | grep -E '^\{"ev": "(built|reference|info|width|cold_suspect|expected|slope|verdict|feed_ref|feed_gate|strict)"|prefill|Error|error|Traceback|tokens' | cut -c1-420 | tee -a "$LOG"
  RC=${PIPESTATUS[0]}; kill $sp 2>/dev/null; wait $sp 2>/dev/null
  MAXL=$(awk 'BEGIN{m=0} {if ($2+0>m) m=$2+0} END{print m}' "$lf"); say "cell $lab rc=$RC max load1 $MAXL ($(wc -l < "$lf") samples)"
}
cell() { # cell <label> <timeout_s> <jsonl> <envs...> -- <python args...>: run_once + the load guard (a contaminated cell that PASSED is rerun once, when the box is quiet)
  local lab=$1 to=$2 jl=$3; shift 3; local first=0 rerun=0 pre; pre=$(load1)
  rm -f "$jl"; run_once "$lab" "$to" "$@"; local rc=$RC; first=$MAXL
  if [ $rc -eq 0 ] && over $MAXL $LOAD_MAX && [ "$RERUN" = 1 ]; then
    say "cell $lab CONTAMINATED (max load1 $MAXL > $LOAD_MAX): rerun once after load1 <= 4 (up to ${QUIET_WAIT}s)"
    mv "$jl" "${jl%.jsonl}_try1.jsonl"; local t0=$(date +%s)
    while over $(load1) 4 && [ $(( $(date +%s) - t0 )) -lt $QUIET_WAIT ]; do sleep 20; done
    rerun=1; rm -f "$jl"; run_once "$lab" "$to" "$@"; rc=$RC
  fi
  local c=false; over $MAXL $LOAD_MAX && c=true
  echo "{\"ev\": \"contamination\", \"cell\": \"$lab\", \"max_load1\": $MAXL, \"pre_load1\": $pre, \"first_max_load1\": $first, \"limit\": $LOAD_MAX, \"contaminated\": $c, \"rerun\": $([ $rerun = 1 ] && echo true || echo false), \"samples\": $(wc -l < "$OUT/${lab}_v4.load")}" | tee -a "$jl" | tee -a "$LOG"
  return $rc
}
W="QWEN4_WIDE=8 QWEN4_WIDE_WIDTHS=4,5,6,8 QWEN4_QSA_INDEX_K2=1 QWEN4_DFL_TAPS=1 QWEN4_WIDE_GDN=$GDN"; G=$T/tests/perf/wide/g1_run_v4.py
FILES=""
for f in $FEEDS; do
  case $f in off|host|dev) ;; *) say "unknown feed '$f' (off|host|dev)"; exit 3;; esac
  JL=$OUT/feed_${TAG}_${f}_v4.jsonl
  if [ "$f" = off ]; then GATE="--tokens-out $REFIDS"; else [ -s "$REFIDS" ] || { say "STOP: no reference ids ($REFIDS): run the off cell first"; exit 3; }; GATE="--tokens-ref $REFIDS"; fi
  cell feed_${TAG}_$f 2400 "$JL" $W QWEN4_WIDE_FEED=$f -- $G $PROMPTS --new-tokens $NEW --widths 8,6,5,4 --repeat $REPEAT $GATE --load-max $LOAD_MAX --out "$JL"
  rc=$?; [ $rc -eq 0 ] || { say "STOP: feed=$f rc=$rc ($([ $rc -eq 4 ] && echo 'a STRICT gate failed: the same-width repeat, or the cross-feed ids differ from off (GDN=serial: also the cross-width ids)' || echo 'cell failed'))"; exit $rc; }
  FILES="$FILES $f=$JL"
done
say "per-phase comparison:"; $PY $TREE/$T/tests/perf/wide/g1_run_v4.py --feed-compare $FILES | tee -a "$LOG"
exit ${PIPESTATUS[0]}
