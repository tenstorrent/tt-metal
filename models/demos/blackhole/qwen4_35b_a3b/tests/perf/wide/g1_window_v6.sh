#!/bin/bash
# G1 chip window v6 (K-H, D-734): the COMMIT-TRACE batch (QWEN4_WIDE_COMMIT_BATCH 0 vs 1) on top of the batched PLE pass (the default since D-733) and READ0 = 8, REAL chunked kernel, REAL text.  NOT RUN by the builder; the coordinator schedules it.
#   4 chips (acquire kh-g1v6 ... 0 1 2 3), load1 <= 4.   (v1 .. v5 are frozen.)
#   bash g1_window_v6.sh            cells: off_c0 off_c1 dev_c0 dev_c1 off_c0d    (FEEDS x COMMITS, then the drift cell: off_c0 again);  each = g1_run_v6.py (= g1_run_v4.py), widths 8 6 5 4; ~6 min with a warm JIT cache
#   TREE=/home/ttuser/ssinghal/wt/qwen4_wide_h5 bash $TREE/models/demos/blackhole/qwen4_35b_a3b/tests/perf/wide/g1_window_v6.sh
# Cell env: the v5 window's (QWEN4_WIDE=8 QWEN4_WIDE_WIDTHS=4,5,6,8 QWEN4_QSA_INDEX_K2=1 QWEN4_DFL_TAPS=1 QWEN4_WIDE_GDN=chunk + the chunk contract env, taskset 0-3, 120 s hang guard, QWEN4_V2_READ0=$READ0 = 8)
#        + QWEN4_WIDE_PLE_BATCH=$PLEB (1, explicit) + QWEN4_WIDE_FEED=<feed> + QWEN4_WIDE_COMMIT_BATCH=<0|1>.
# What c1 changes: the commit trace's PLE ring write, W x where(write_mask[c], stash_buf[c], ring) over the 4.7 MB ring (38.8 us each: 580 us of the commit trace at W = 8) -> ONE gather matmul + ONE where (model: ~340..360 us, flat in W; ttsim: bit-equal ring);
#   the PLE pass keeps the compact xn instead of W - 1 stash matmuls; feed dev no longer derives the rotated tap / write masks; the commit feeds 2 small masks instead of W - 1 write masks (off / host) or adv32 (dev).  The GDN committer / the advance table (K-A's seam) are untouched.
# env: TREE (default wt/qwen4_wide_h5), GDN=chunk|serial, FEEDS="off dev" (off first: its c0 cell writes the reference ids), COMMITS="0 1" (c0 first), PLEB=1, DRIFT=1 (a last off_c0 cell; DRIFT=0 skips it), READ0=8,
#        PTAG, KH_CACHE=<dir>, NEW=<new tokens, 96>, FORCE=1 (start at load1 > 4), PROMPTS_FILE / PLEN (v4's: the first quartet of g0/ti_prompts_v1.json = 4 x 64 ids of real text), XENV="A=1 B=0" (extra env of every cell), TIME_CPUS=0-3 (the CPU rule),
#        LOAD_MAX=4.5, RERUN=1, QUIET_WAIT=600, REPEAT=1|0, V5REF=<the v5 window's reference ids> (default dfl_kh/g1/feed_chunk_ref_v5.json: informational comparison at the end).
# Gates (g1_run_v4.py inside every cell, STRICT): the same-width REPEAT ids, and the CROSS-CELL ids: every cell but the first (off, COMMIT_BATCH=0: it writes $OUT/feed_<tag>_ref_v6.json) must emit the SAME ids as it at every width, zero-draft and oracle-corrupted
#   (= the cross-flag gate off_c1 / dev_c1 == off_c0, and the cross-feed one dev_c0 == off_c0).  The gather commit is bit-equal to the where chain in the ttsim gate (dfl_kh/g1/commit_batch_sim_v6.jsonl): a difference is a bug, not noise.
# Table (g1_run_v6.py --commit-compare): per feed and width the commit trace us of both flags against the model band, P, B, the loop wall, the replay total, the commit slope per row, the saving at W = 8, the drift cell.
# exit: 0 PASS | 1 the batched commit is not faster than the where chain at some width | 3 preflight / no claim | 4 a strict gate failed | 5 timing contaminated after the rerun | 124 a cell timed out | other = the cell's rc
# A failing cell STOPS the sequence (report, do not retry).  Do not edit while it runs (fixes go in g1_window_v7.sh).
P=${P:-/home/ttuser/ssinghal/qwen4_program}; CH=${CH:-$P/bin/chips.sh}; TREE=${TREE:-/home/ttuser/ssinghal/wt/qwen4_wide_h5}; BUILT=${BUILT:-/home/ttuser/ssinghal/wt/qwen4_merged_build}
PY=${PY:-/home/ttuser/ssinghal/main/tt-metal/python_env/bin/python}; TASK=kh-g1v6; GDN=${GDN:-chunk}; FEEDS=${FEEDS:-off dev}; COMMITS=${COMMITS:-0 1}; PLEB=${PLEB:-1}; DRIFT=${DRIFT:-1}; READ0=${READ0:-8}; NEW=${NEW:-96}
TIME_CPUS=${TIME_CPUS:-0-3}; LOAD_MAX=${LOAD_MAX:-4.5}; RERUN=${RERUN:-1}; QUIET_WAIT=${QUIET_WAIT:-600}; REPEAT=${REPEAT:-$([ "$GDN" = chunk ] && echo 1 || echo 0)}
T=models/demos/blackhole/qwen4_35b_a3b; OUT=$P/dfl_kh/g1; mkdir -p "$OUT"; LOG=$OUT/window_v6_$(date -u +%m%d_%H%MZ)_$GDN.log
SFX=${PTAG:+_$PTAG}; TAG=${GDN}${SFX}; REFIDS=$OUT/feed_${TAG}_ref_v6.json; V5REF=${V5REF:-$OUT/feed_${TAG}_ref_v5.json}
say() { echo "$(date -u +%H:%M:%SZ) $*" | tee -a "$LOG"; }
# prompts: real text by default (the first quartet of the TI set: 4 x 64 ids); an explicit PROMPTS_FILE that is missing is an error, the default missing falls back to random ids
PF=${PROMPTS_FILE-$P/g0/ti_prompts_v1.json}
if [ "$PF" = random ] || { [ -z "${PROMPTS_FILE:-}" ] && [ ! -s "$PF" ]; }; then PF=""; PLEN=${PLEN:-16}; else PLEN=${PLEN:-64}; fi
PROMPTS="--users 4 --prompt-len $PLEN --seed 0 --context 8192"; [ -n "$PF" ] && PROMPTS="$PROMPTS --prompts-file $PF"
if [ -n "$PF" ]; then
  [ -s "$PF" ] || { say "PREFLIGHT: PROMPTS_FILE $PF missing"; exit 3; }
  $PY -c "import json,sys;p=json.load(open('$PF'))[:4];sys.exit(0 if len(p)==4 and all(isinstance(x,list) and len(x)>=$PLEN for x in p) else 1)" || { say "PREFLIGHT: the first 4 prompts of $PF are not token-id lists of >= $PLEN ids (text prompts: a plain list of strings is tokenized by decode_demo and must be >= $PLEN ids too: pass id lists)"; exit 3; }
fi
for f in tests/perf/wide/g1_run_v6.py tests/perf/wide/g1_run_v5.py tests/perf/wide/g1_run_v4.py tests/perf/wide/commit_batch_model.py ttnn/wide_feed.py ttnn/wide_feed_dev.py ttnn/wide_ple_batch.py; do
  [ -f "$TREE/$T/$f" ] || { say "PREFLIGHT: $TREE/$T/$f missing (wrong TREE: the K-H branch ssinghal/qwen4-wide-ple-batch-v5 with the D-734 commit)"; exit 3; }
done
if [ "$GDN" = chunk ]; then
  grep -q "QWEN4_WIDE_GDN" "$TREE/$T/ttnn/mtp_wide.py" && grep -q "QWEN4_GDN_CHUNK_REAL" "$TREE/$T/ttnn/dfl/chunk_plan.py" || { say "PREFLIGHT: GDN=chunk but $TREE has no K-A chunk wiring / real kernel (QWEN4_WIDE_GDN in mtp_wide.py, QWEN4_GDN_CHUNK_REAL in dfl/chunk_plan.py)"; exit 3; }
  # the chunk contract env (as K-A's ka_wide_chunk_window.sh chunk cell minus TIMING_ONLY, and the coordinator's queue_g1v3d.sh); anything already exported wins
  export QWEN4_GDN_COMMIT_WIDE=${QWEN4_GDN_COMMIT_WIDE:-1} QWEN4_GDN_DEPTH_OUT=${QWEN4_GDN_DEPTH_OUT:-1} QWEN4_GDN_DEPTH_IN_ITEMS=${QWEN4_GDN_DEPTH_IN_ITEMS:-1} QWEN4_GDN_TAPS_PACKED=${QWEN4_GDN_TAPS_PACKED:-1}
  export QWEN4_GDN_OUTLINE=${QWEN4_GDN_OUTLINE:-1} QWEN4_GDN_CHUNK_OPT=${QWEN4_GDN_CHUNK_OPT:-127} QWEN4_GDN_FILL_UNROLL=${QWEN4_GDN_FILL_UNROLL:-1}
fi
grep -q "QWEN4_WIDE_COMMIT_BATCH" "$TREE/$T/ttnn/wide_feed.py" && grep -q "class CommitBatch" "$TREE/$T/ttnn/wide_ple_batch.py" && grep -q "def wide_read0" "$TREE/$T/ttnn/mtp_wide.py" || { say "PREFLIGHT: $TREE has no QWEN4_WIDE_COMMIT_BATCH (wide_feed.py) / CommitBatch (wide_ple_batch.py) / wide_read0 (mtp_wide.py)"; exit 3; }
[ -d "$BUILT/build" ] || { say "PREFLIGHT: $BUILT has no build/ (BUILT is the built tree)"; exit 3; }
[ -z "$(git -C "$TREE" status --porcelain --untracked-files=no 2>/dev/null)" ] || say "WARN: $TREE has uncommitted changes"
load1() { cut -d' ' -f1 /proc/loadavg; }
over() { awk "BEGIN{exit !($1 > $2)}"; }   # over <a> <b>: a > b
L1=$(load1); say "G1 v6 commit batch: tree=$TREE ($(git -C "$TREE" rev-parse --short HEAD 2>/dev/null)) built=$BUILT gdn=$GDN feeds='$FEEDS' commits='$COMMITS' pleb=$PLEB drift=$DRIFT read0=$READ0 prompts=${PF:-random} plen=$PLEN cpus=$TIME_CPUS repeat=$REPEAT load1=$L1"
if over $L1 4 && [ "${FORCE:-0}" != 1 ]; then say "PREFLIGHT: load1 $L1 > 4 contaminates the timing (FORCE=1 to run anyway)"; exit 3; fi
$CH acquire $TASK 120 0 1 2 3 | tee -a "$LOG"; [ "${PIPESTATUS[0]}" = 0 ] || { say "no claim"; exit 3; }
trap '$CH release $TASK | tee -a "$LOG"' EXIT
CACHE=""; [ -n "${KH_CACHE:-}" ] && CACHE="export TT_METAL_CACHE=$KH_CACHE;"
RC=0; MAXL=0
run_once() { # run_once <label> <timeout_s> <envs...> -- <python args...>: one attempt; RC = the cell's rc, MAXL = the largest load1 sample (every 5 s) while it ran
  local lab=$1 to=$2; shift 2; local envs=(); while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
  local lf="$OUT/${lab}_v6.load"; : > "$lf"
  ( while :; do echo "$(date +%s) $(load1)" >> "$lf"; sleep 5; done ) & local sp=$!
  say "cell $lab (timeout ${to}s): ${envs[*]} ${XENV:-} -- $*"
  timeout -s TERM $to $CH run $TASK -- bash -c ". $P/b5/b5-model/p0/p0_tree_env_v1.sh $TREE $BUILT && cd $TREE && $CACHE env TT_METAL_OPERATION_TIMEOUT_SECONDS=120 ${envs[*]} ${XENV:-} taskset -c $TIME_CPUS $PY $*" 2>&1 \
    | grep -v -E "UMD|info +\|" | tee "$OUT/${lab}_v6.log" | grep -E '^\{"ev": "(built|reference|info|width|cold_suspect|expected|slope|verdict|feed_ref|feed_gate|strict)"|prefill|Error|error|Traceback|tokens' | cut -c1-420 | tee -a "$LOG"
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
  echo "{\"ev\": \"contamination\", \"cell\": \"$lab\", \"max_load1\": $MAXL, \"pre_load1\": $pre, \"first_max_load1\": $first, \"limit\": $LOAD_MAX, \"contaminated\": $c, \"rerun\": $([ $rerun = 1 ] && echo true || echo false), \"samples\": $(wc -l < "$OUT/${lab}_v6.load")}" | tee -a "$jl" | tee -a "$LOG"
  return $rc
}
W="QWEN4_WIDE=8 QWEN4_WIDE_WIDTHS=4,5,6,8 QWEN4_QSA_INDEX_K2=1 QWEN4_DFL_TAPS=1 QWEN4_WIDE_GDN=$GDN QWEN4_V2_READ0=$READ0"; G=$T/tests/perf/wide/g1_run_v6.py
for c in $COMMITS; do case $c in 0|1) ;; *) say "unknown commit flag '$c' (0|1)"; exit 3;; esac; done
for f in $FEEDS; do case $f in off|host|dev) ;; *) say "unknown feed '$f' (off|host|dev)"; exit 3;; esac; done
FILES=""; FIRST=1
one() { # one <feed> <commit> <tag-suffix>: a cell; the very first cell of the window writes the reference ids, every other cell is gated against them
  local f=$1 b=$2 sx=$3 lab="feed_${TAG}_${1}_c${2}${3}"
  local JL=$OUT/${lab}_v6.jsonl
  if [ $FIRST = 1 ]; then GATE="--tokens-out $REFIDS"; FIRST=0; else [ -s "$REFIDS" ] || { say "STOP: no reference ids ($REFIDS): the first cell must run (and pass) first"; exit 3; }; GATE="--tokens-ref $REFIDS"; fi
  cell $lab 2400 "$JL" $W QWEN4_WIDE_FEED=$f QWEN4_WIDE_PLE_BATCH=$PLEB QWEN4_WIDE_COMMIT_BATCH=$b -- $G $PROMPTS --new-tokens $NEW --widths 8,6,5,4 --repeat $REPEAT $GATE --load-max $LOAD_MAX --out "$JL"
  local rc=$?
  echo "{\"ev\": \"cell_env\", \"feed\": \"$f\", \"ple_batch\": $PLEB, \"commit_batch\": $b, \"read0\": \"$READ0\", \"gdn\": \"$GDN\", \"cell\": \"$lab\"}" >> "$JL"
  [ $rc -eq 0 ] || { say "STOP: cell $lab rc=$rc ($([ $rc -eq 4 ] && echo 'a STRICT gate failed: the same-width repeat, or the ids differ from the first cell (cross-flag / cross-feed)' || echo 'cell failed'))"; exit $rc; }
  FILES="$FILES ${f}_c${b}${sx}=$JL"
}
# the first cell is always feed=first-of-FEEDS, commit=first-of-COMMITS (off / 0 by default: the where-chain baseline writes the reference)
for f in $FEEDS; do for b in $COMMITS; do one $f $b ""; done; done
if [ "$DRIFT" = 1 ]; then one ${FEEDS%% *} ${COMMITS%% *} d; fi
IDS=""; [ -s "$V5REF" ] && IDS="--ids $REFIDS --ids-vs $V5REF"
say "commit table (model = commit_batch_model.py):"; $PY $TREE/$T/tests/perf/wide/g1_run_v6.py --commit-compare $FILES $IDS | tee -a "$LOG"
exit ${PIPESTATUS[0]}
