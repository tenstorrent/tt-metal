#!/bin/bash
# G2 verify-offset A/B window v1 (K-H, D-740).  NOT RUN by the builder; the coordinator schedules it.  4 chips (claim kh-g2ab1 on 0 1 2 3), ~15 min.
# QUESTION (D-739): the verify interval of the in-loop G2 run is 19.70 ms; the same ``WideRound.wall_s`` is 16.06 ms in G1 v6 (W = 8, chunk kernel, PLE_BATCH = 1, COMMIT_BATCH = 1, dev feed, READ0 = 8, DFL_TAPS = 1 in both).  +3.6 ms, flat in
# position, the same with both batches off, independent of the accept pattern.  Which of {the drafter's presence, depth / real text, the g2_run harness} owns it?
# CELLS (``g2_ab_run_v1.py`` = g2_run.py with the drafter replaced by a stub + per-round host phases + scheduler probes; the verify model, env and flags are the plan of record of g2_window_v3.sh in every cell):
#   stub_short   NO drafter, zero drafts (AL 1: the G1 loop), 2 quartets of 64-token prompts, 128 new tokens, context 2304 (K-E main's)  -> G1's depth through g2_run's harness.   ~ 16.1 if the harness is clean.
#   stub_g1cfg   (only when stub_short > G1 + 1 ms) the same with G1's config: OMP_NUM_THREADS = 4, torch threads 4, context 8192                -> harness / config term.
#   real_short   the REAL mesh drafter (eager, as K-E's main), the same prompts as stub_short                                                     -> real_short - stub_short = the drafter's presence, same window, same depth.
#   stub_long    NO drafter; the first QUARTETS (6) AgentX quartets of K-E's main (128 .. 2048 tokens) with the drafts REPLAYING main's accept pattern round by round (ids + accepts of dfl_kh/g2/g2v3_1215_1837Z_*)  -> stub_long - stub_short =
#                depth + real text + accept pattern; main - stub_long = the drafter's presence at depth (other window).  ids vs main's: ``ids_ref`` records.
# Table: ``g2_ab_run_v1.py report`` (per cell verify median / IQR / percentiles, by round index, by depth, host phases (feed vs read_wait), run-queue delay per round, the attribution of the offset, the largest term).
# Reading it: stub_short ~ G1 (16.1) and real_short ~ 19.4  => the drafter's presence owns it (device state / host threads: compare read_wait vs feed phases and the sched columns);  stub_short ~ 19.4 => the harness (see stub_g1cfg);
#   stub_long >> stub_short => depth.  The box drifts +-0.9 ms between windows: compare cells of THIS window.
#   TREE=/home/ttuser/ssinghal/wt/qwen4_wide_g2b bash <h5>/models/demos/blackhole/qwen4_35b_a3b/tests/perf/wide/g2_ab_v1.sh        (queue: queue_g2ab_v1.sh; the runner and this file live on the h5 line, g2_run.py + the drafter in TREE)
# env: TREE (default wt/qwen4_wide_g2b: g2_run.py, the mesh drafter, K-A's kernels), BUILT, KH_CACHE=<warm TT_METAL_CACHE: a cold chunked boot is 47-75 min>, SQ=2 (short quartets), SNEW=128, LQ=6 (long quartets), CTX=2304, CELLS="stub_short real_short stub_long"
#   (add stub_g1cfg to force it), G1MARGIN=1.0, READ0=8, XENV, TI_DIR unused, TIME_CPUS=0-3 (the CPU rule), LOAD_MAX=4.5, RERUN=1, QUIET_WAIT=600, CLAIM_MIN=90, FORCE=1.
# Load guard: preflight load1 <= LOAD_MAX (else exit 3); every cell samples load1 every 5 s: a cell that COMPLETED with max load1 > LOAD_MAX is rerun ONCE when the box is quiet (<= 4, up to QUIET_WAIT s); still contaminated -> exit 5 (the table is still printed).
# exit: 0 all cells ran | 2 a cell crashed (the others still ran, the table is printed) | 3 preflight / load / no claim (RETRYABLE: queue_g2ab_v1.sh) | 5 timing contaminated after the rerun | 124 a cell timed out.   Do not edit while it runs (fixes go in g2_ab_v2.sh).
P=${P:-/home/ttuser/ssinghal/qwen4_program}; CH=${CH:-$P/bin/chips.sh}; TREE=${TREE:-/home/ttuser/ssinghal/wt/qwen4_wide_g2b}; BUILT=${BUILT:-/home/ttuser/ssinghal/wt/qwen4_merged_build}
PY=${PY:-/home/ttuser/ssinghal/main/tt-metal/python_env/bin/python}; TASK=kh-g2ab1; T=models/demos/blackhole/qwen4_35b_a3b
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); RUNNER=$HERE/g2_ab_run_v1.py; G2DIR=$TREE/$T/tests/perf/wide
SQ=${SQ:-2}; SNEW=${SNEW:-128}; LQ=${LQ:-6}; CTX=${CTX:-2304}; READ0=${READ0:-8}; CELLS=${CELLS:-stub_short real_short stub_long}; G1MARGIN=${G1MARGIN:-1.0}
TIME_CPUS=${TIME_CPUS:-0-3}; LOAD_MAX=${LOAD_MAX:-4.5}; RERUN=${RERUN:-1}; QUIET_WAIT=${QUIET_WAIT:-600}; CLAIM_MIN=${CLAIM_MIN:-90}
MAIN_IDS=${MAIN_IDS:-$P/dfl_kh/g2/g2v3_1215_1837Z_ids.json}; MAIN_ROUNDS=${MAIN_ROUNDS:-$P/dfl_kh/g2/g2v3_1215_1837Z_main_rounds.jsonl}
OUT=${OUT:-$P/dfl_kh/g2}; mkdir -p "$OUT"; STAMP=$(date -u +%m%d_%H%MZ); LOG=$OUT/g2ab1_window_$STAMP.log
say() { echo "$(date -u +%H:%M:%SZ) $*" | tee -a "$LOG"; }
load1() { cut -d' ' -f1 /proc/loadavg; }
over() { awk "BEGIN{exit !($1 > $2)}"; }   # over <a> <b>: a > b
[ -f "$RUNNER" ] || { say "PREFLIGHT: $RUNNER missing"; exit 3; }
for f in tests/perf/wide/g2_run.py ttnn/draft/mesh.py ttnn/draft/drafter.py ttnn/hc_taps.py ttnn/mtp_wide.py ttnn/wide_feed.py ttnn/wide_ple_batch.py tests/perf/wide/g1_run_v4.py; do
  [ -f "$TREE/$T/$f" ] || { say "PREFLIGHT: $TREE/$T/$f missing (wrong TREE: needs the h5 line merged with the K-E line = ssinghal/qwen4-wide-g2b)"; exit 3; }
done
grep -q "QWEN4_WIDE_GDN" "$TREE/$T/ttnn/mtp_wide.py" && grep -q "QWEN4_GDN_CHUNK_REAL" "$TREE/$T/ttnn/dfl/chunk_plan.py" || { say "PREFLIGHT: $TREE has no K-A chunk wiring / real kernel"; exit 3; }
grep -q "QWEN4_WIDE_COMMIT_BATCH" "$TREE/$T/ttnn/wide_feed.py" && grep -q "def wide_read0" "$TREE/$T/ttnn/mtp_wide.py" || { say "PREFLIGHT: $TREE is not the h5 line (COMMIT_BATCH / wide_read0 missing)"; exit 3; }
SC=$($PY $RUNNER selfcheck $G2DIR 2>&1 | tail -n1); [ "$SC" = ok ] || { say "PREFLIGHT: g2_run.py in $G2DIR does not have the hooks this runner patches ($SC)"; exit 3; }
[ -s "$MAIN_IDS" ] && [ -s "$MAIN_ROUNDS" ] || { say "PREFLIGHT: the replay references ($MAIN_IDS, $MAIN_ROUNDS) are missing"; exit 3; }
[ -s "$P/g0/ti_prompts_v1.json" ] && (cd "$P/g0" && sha256sum -c ti_prompts_v1.sha256 >/dev/null 2>&1) || { say "PREFLIGHT: g0/ti_prompts_v1.json missing or its sha256 differs (K-A D-726)"; exit 3; }
[ -d "$BUILT/build" ] || { say "PREFLIGHT: $BUILT has no build/"; exit 3; }
L1=$(load1); say "G2 A/B v1: tree=$TREE ($(git -C "$TREE" rev-parse --short HEAD 2>/dev/null)) runner=$RUNNER cells='$CELLS' SQ=$SQ SNEW=$SNEW LQ=$LQ ctx=$CTX read0=$READ0 cpus=$TIME_CPUS load1=$L1"
if over $L1 $LOAD_MAX && [ "${FORCE:-0}" != 1 ]; then say "PREFLIGHT: load1 $L1 > $LOAD_MAX contaminates the timing (FORCE=1 to run anyway)"; exit 3; fi
$CH acquire $TASK $CLAIM_MIN 0 1 2 3 | tee -a "$LOG"; [ "${PIPESTATUS[0]}" = 0 ] || { say "no claim"; exit 3; }
trap '$CH release $TASK | tee -a "$LOG"' EXIT
CACHE=""; [ -n "${KH_CACHE:-}" ] && CACHE="export TT_METAL_CACHE=$KH_CACHE;"
RC=0; MAXL=0; CONTAM=false
run_once() { # run_once <label> <timeout_s> <grep> <env assignments...> -- <python args...>: one attempt; RC = the cell's rc, MAXL = the largest load1 sample (every 5 s) while it ran
  local lab=$1 to=$2 g=$3; shift 3; local envs=(); while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
  local lf="$OUT/g2ab1_${STAMP}_$lab.load"; : > "$lf"
  ( while :; do echo "$(date +%s) $(load1)" >> "$lf"; sleep 5; done ) & local sp=$!
  say "cell $lab (timeout ${to}s): ${envs[*]} ${XENV:-} -- $*"
  timeout -s TERM $to $CH run $TASK -- bash -c ". $P/b5/b5-model/p0/p0_tree_env_v1.sh $TREE $BUILT && cd $TREE && $CACHE env TT_METAL_OPERATION_TIMEOUT_SECONDS=120 OMP_NUM_THREADS=1 ${envs[*]} ${XENV:-} taskset -c $TIME_CPUS $PY $*" 2>&1 \
    | grep -v -E "UMD|info +\|" | tee "$OUT/g2ab1_${STAMP}_$lab.log" | grep -E "$g|FATAL|Error|error|Traceback|STUB" | cut -c1-600 | tee -a "$LOG"
  RC=${PIPESTATUS[0]}; kill $sp 2>/dev/null; wait $sp 2>/dev/null
  MAXL=$(awk 'BEGIN{m=0} {if ($2+0>m) m=$2+0} END{print m}' "$lf"); say "cell $lab rc=$RC max load1 $MAXL ($(wc -l < "$lf") samples)"
}
cell() { # cell <label> <timeout_s> <grep> <jsonl> <env...> -- <python args...>: run_once + the load guard (a contaminated cell that COMPLETED (rc 0) is rerun once, when the box is quiet)
  local lab=$1 to=$2 g=$3 jl=$4; shift 4; local rerun=0 pre first; pre=$(load1)
  rm -f "$jl" "${jl%.jsonl}_rounds.jsonl" "${jl%.jsonl}_probe.jsonl"; run_once "$lab" "$to" "$g" "$@"; local rc=$RC; first=$MAXL
  if [ $rc -eq 0 ] && over $MAXL $LOAD_MAX && [ "$RERUN" = 1 ]; then
    say "cell $lab CONTAMINATED (max load1 $MAXL > $LOAD_MAX): rerun once after load1 <= 4 (up to ${QUIET_WAIT}s)"
    mv "$jl" "${jl%.jsonl}_try1.jsonl"; local t0=$(date +%s)
    while over $(load1) 4 && [ $(( $(date +%s) - t0 )) -lt $QUIET_WAIT ]; do sleep 20; done
    rerun=1; rm -f "${jl%.jsonl}_rounds.jsonl" "${jl%.jsonl}_probe.jsonl"; run_once "$lab" "$to" "$g" "$@"; rc=$RC
  fi
  local c=false; over $MAXL $LOAD_MAX && c=true
  echo "{\"ev\": \"contamination\", \"cell\": \"$lab\", \"max_load1\": $MAXL, \"pre_load1\": $pre, \"first_max_load1\": $first, \"limit\": $LOAD_MAX, \"contaminated\": $c, \"rerun\": $([ $rerun = 1 ] && echo true || echo false)}" | tee -a "$jl" | tee -a "$LOG"
  [ $c = true ] && CONTAM=true; return $rc
}
# the plan-of-record env of every cell (= g2_window_v3.sh): the K-H chunk contract + the h5 verify levers
CHUNK="QWEN4_GDN_COMMIT_WIDE=${QWEN4_GDN_COMMIT_WIDE:-1} QWEN4_GDN_DEPTH_OUT=${QWEN4_GDN_DEPTH_OUT:-1} QWEN4_GDN_DEPTH_IN_ITEMS=${QWEN4_GDN_DEPTH_IN_ITEMS:-1} QWEN4_GDN_TAPS_PACKED=${QWEN4_GDN_TAPS_PACKED:-1} QWEN4_GDN_OUTLINE=${QWEN4_GDN_OUTLINE:-1} QWEN4_GDN_CHUNK_OPT=${QWEN4_GDN_CHUNK_OPT:-127} QWEN4_GDN_FILL_UNROLL=${QWEN4_GDN_FILL_UNROLL:-1}"
W="QWEN4_WIDE=8 QWEN4_WIDE_WIDTHS=8 QWEN4_QSA_INDEX_K2=1 QWEN4_DFL_TAPS=1 QWEN4_WIDE_GDN=chunk $CHUNK QWEN4_V2_READ0=$READ0 QWEN4_WIDE_FEED=dev QWEN4_WIDE_PLE_BATCH=1 QWEN4_WIDE_COMMIT_BATCH=1"
GREP='^\{"ev": "(built|batch|ids_ref|verdict|contamination)"|prefill|STUB|mesh drafter'
files() { J=$OUT/g2ab1_${STAMP}_$1.jsonl; R=$OUT/g2ab1_${STAMP}_$1_rounds.jsonl; PR=$OUT/g2ab1_${STAMP}_$1_probe.jsonl; }
COMMON="--ring prefill --cold-quartets 0 --ti-dir $OUT/no_ti --token-gate info --al-gate 0 --trace-mb 768"
ANYRC=0
docell() { # docell <label>
  local lab=$1 a e=""; files $lab
  case $lab in
    stub_short) a="--stub zero --prompt-len 64 --quartets $SQ --new-tokens $SNEW --context $CTX";;
    stub_g1cfg) a="--stub zero --prompt-len 64 --quartets $SQ --new-tokens $SNEW --context 8192 --torch-threads 4"; e="OMP_NUM_THREADS=4";;
    real_short) a="--stub none --prompt-len 64 --quartets $SQ --new-tokens $SNEW --context $CTX";;
    stub_long)  a="--stub replay --kinds agentx --quartets $LQ --new-tokens 128 --context $CTX --ids-ref $MAIN_IDS --acc-ref $MAIN_ROUNDS --tokens-ref $MAIN_IDS";;
    *) say "unknown cell $lab"; return 2;;
  esac
  cell $lab 1800 "$GREP" "$J" $W $e -- $RUNNER --g2-dir $G2DIR $a $COMMON --out $J --rounds-out $R --probe-out $PR
  local rc=$?; say "$lab rc=$rc"; [ $rc -ne 0 ] && ANYRC=2; return 0
}
for lab in $CELLS; do
  docell $lab
  if [ "$lab" = stub_short ] && ! echo " $CELLS " | grep -q " stub_g1cfg "; then
    files stub_short; m=$($PY $RUNNER median "$R" 2>/dev/null | tail -n1); g=$($PY -c "import sys; sys.path.insert(0,'$HERE'); import g2_ab_run_v1 as m; print(m.g1_launch_read())" 2>/dev/null | tail -n1)
    say "stub_short verify median $m ms vs G1 launch_read $g ms (margin $G1MARGIN)"
    if [ -n "$m" ] && [ -n "$g" ] && [ "$m" != nan ] && over $m $(awk "BEGIN{print $g + $G1MARGIN}"); then say "stub_short is above G1 + $G1MARGIN ms: the harness / config is in play, running stub_g1cfg"; docell stub_g1cfg; fi
  fi
done
say "table (g2_ab_run_v1.py report):"; $PY $RUNNER report --dir $OUT --stamp $STAMP --json $OUT/g2ab1_${STAMP}_report.json 2>&1 | tee -a "$LOG"
rc=$ANYRC; [ "$CONTAM" = true ] && [ $rc -eq 0 ] && { say "timing CONTAMINATED after the rerun (max load1 > $LOAD_MAX): the table stands only as a ranking"; rc=5; }
say "G2 A/B v1 done rc=$rc (report $OUT/g2ab1_${STAMP}_report.json)"
$P/bin/receipt.sh "$TREE" "$OUT/g2ab1_${STAMP}_report.json" "bash g2_ab_v1.sh (D-740: G2 verify offset A/B)" 2>/dev/null
exit $rc
