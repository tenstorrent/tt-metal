#!/bin/bash
# G2 verify-offset A/B window v2 (K-H, D-740 follow-up; v1 = g2_ab_v1.sh is frozen).  NOT RUN by the builder; the coordinator schedules it.  4 chips (claim kh-g2ab2 on 0 1 2 3), ~20 min.
# QUESTION (D-741): the verify interval of the CLEAN production-shaped in-loop run (traced mesh drafter, g2v4 run A, 15 AgentX quartets) is 18.60 ms; the same ``WideRound.wall_s`` is 16.06 ms in G1 v6 (W = 8, chunk kernel,
# PLE_BATCH = 1, COMMIT_BATCH = 1, dev feed, READ0 = 8, DFL_TAPS = 1 in both): +2.5 ms (the eager drafter's host dispatch, -1.1 ms, is already gone; the load contamination of the first traced run was NOT the cause: 18.52 vs 18.60).
# The device is IDLE for ~5 ms between the commit and the next verify launch in G2 (A trace + host merge + B) and busy with the commit trace in G1.  Which of {the harness, depth, the IDLE GAP, the drafter's own activity} owns it?
# CELLS (``g2_ab_run_v2.py`` = v1's stub / replay / probe loop around g2_run.py + ``--gap-ms``: the stub hook waits GAP_MS with NO device work; the verify model, env and flags are the plan of record of g2_window_v4.sh in every cell):
#   stub_short   NO drafter, zero drafts (AL 1: the G1 loop), 2 quartets of 64-token prompts, 128 new tokens, context 2304      -> G1's depth through g2_run's harness.  ~ 16.1 if the harness is clean.
#   idle_short   the same + a GAP_MS (5.1) sleep in the hook after the commit: the verify is launched on an idle device after the same host-visible gap      -> idle_short - stub_short = the idle gap alone.
#   real_short   the REAL mesh drafter, TRACED (production shape, --trace-draft, trace region 1024), the same prompts                                     -> real_short - idle_short = the drafter's own activity beyond the gap.
#   stub_long    NO drafter; the first LQ (6) AgentX quartets of the clean traced run A (128 .. 2048 tokens), the drafts REPLAYING its accept pattern round by round (ids_ref records)        -> stub_long - stub_short = depth + real text + accept pattern.
#   idle_long    stub_long + the GAP_MS sleep                                                                                                                -> idle_long - stub_long = the idle gap at depth; run A (same quartets, other window) - idle_long = the drafter's own activity at depth.
#   spin_short   (optional: CELLS) idle_short with a BUSY-WAIT gap (the host core stays busy like the real merge)                                              -> spin_short - idle_short = host-busy vs host-idle gap.
#   stub_g1cfg   (only when stub_short > G1 + 1 ms) the same with G1's config: OMP_NUM_THREADS = 4, torch threads 4, context 8192                           -> harness / config term.
# Table: ``g2_ab_run_v2.py report`` (v1's table + the idle terms + COMPONENTS of (run A - G1) = harness + depth + idle gap + the drafter's own activity, and the LARGEST COMPONENT).
# Reading it: idle_short ~ stub_short + 2 => the IDLE GAP owns it (device clock / power / dispatch wake after a ~5 ms idle; the levers are: shorten or hide the host gap (device merge D-738 2b, one composer read) or keep the device busy through it);
#   idle_short ~ stub_short and real_short ~ 18.4 => the drafter's own activity (its device burst / state: read_wait up with feed flat) ;  stub_short ~ 18.4 => the harness (stub_g1cfg); stub_long >> stub_short => depth.
#   The box drifts +-0.9 ms between windows: compare cells of THIS window.
#   TREE=/home/ttuser/ssinghal/wt/qwen4_wide_g2b bash <h5>/models/demos/blackhole/qwen4_35b_a3b/tests/perf/wide/g2_ab_v2.sh        (queue: queue_g2ab_v2.sh; the runner and this file live on the h5 line, g2_run.py + the drafter in TREE)
# env: TREE (default wt/qwen4_wide_g2b: g2_run.py, the mesh drafter, K-A's kernels), BUILT, KH_CACHE=<warm TT_METAL_CACHE: a cold chunked boot is 47-75 min>, SQ=2 (short quartets), SNEW=128, LQ=6 (long quartets), CTX=2304, GAP_MS=5.1,
#   CELLS="stub_short idle_short real_short stub_long idle_long" (add spin_short / stub_g1cfg to force them), G1MARGIN=1.0, READ0=8, TRACE_MB=1024, XENV, TIME_CPUS=0-3 (the CPU rule), LOAD_MAX=4.5, RERUN=1, QUIET_WAIT=600, CLAIM_MIN=90, FORCE=1.
# Load guard: preflight load1 <= LOAD_MAX (else exit 3); every cell samples load1 every 5 s: a cell that COMPLETED with max load1 > LOAD_MAX is rerun ONCE when the box is quiet (<= 4, up to QUIET_WAIT s); still contaminated -> exit 5 (the table is still printed).
# exit: 0 all cells ran | 2 a cell crashed (the others still ran, the table is printed) | 3 preflight / load / no claim (RETRYABLE: queue_g2ab_v2.sh) | 5 timing contaminated after the rerun | 124 a cell timed out.   Do not edit while it runs (fixes go in g2_ab_v3.sh).
P=${P:-/home/ttuser/ssinghal/qwen4_program}; CH=${CH:-$P/bin/chips.sh}; TREE=${TREE:-/home/ttuser/ssinghal/wt/qwen4_wide_g2b}; BUILT=${BUILT:-/home/ttuser/ssinghal/wt/qwen4_merged_build}
PY=${PY:-/home/ttuser/ssinghal/main/tt-metal/python_env/bin/python}; TASK=kh-g2ab2; T=models/demos/blackhole/qwen4_35b_a3b
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); RUNNER=$HERE/g2_ab_run_v2.py; G2DIR=$TREE/$T/tests/perf/wide
SQ=${SQ:-2}; SNEW=${SNEW:-128}; LQ=${LQ:-6}; CTX=${CTX:-2304}; READ0=${READ0:-8}; CELLS=${CELLS:-stub_short idle_short real_short stub_long idle_long}; GAP_MS=${GAP_MS:-5.1}; TRACE_MB=${TRACE_MB:-1024}; G1MARGIN=${G1MARGIN:-1.0}
TIME_CPUS=${TIME_CPUS:-0-3}; LOAD_MAX=${LOAD_MAX:-4.5}; RERUN=${RERUN:-1}; QUIET_WAIT=${QUIET_WAIT:-600}; CLAIM_MIN=${CLAIM_MIN:-90}
MAIN_IDS=${MAIN_IDS:-$P/dfl_kh/g2/g2v4_1215_1905Z_ids.json}; MAIN_ROUNDS=${MAIN_ROUNDS:-$P/dfl_kh/g2/g2v4_1215_1905Z_main_rounds.jsonl}
OUT=${OUT:-$P/dfl_kh/g2}; mkdir -p "$OUT"; STAMP=$(date -u +%m%d_%H%MZ); LOG=$OUT/g2ab2_window_$STAMP.log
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
L1=$(load1); say "G2 A/B v2: tree=$TREE ($(git -C "$TREE" rev-parse --short HEAD 2>/dev/null)) runner=$RUNNER cells='$CELLS' SQ=$SQ SNEW=$SNEW LQ=$LQ ctx=$CTX read0=$READ0 cpus=$TIME_CPUS load1=$L1"
if over $L1 $LOAD_MAX && [ "${FORCE:-0}" != 1 ]; then say "PREFLIGHT: load1 $L1 > $LOAD_MAX contaminates the timing (FORCE=1 to run anyway)"; exit 3; fi
$CH acquire $TASK $CLAIM_MIN 0 1 2 3 | tee -a "$LOG"; [ "${PIPESTATUS[0]}" = 0 ] || { say "no claim"; exit 3; }
trap '$CH release $TASK | tee -a "$LOG"' EXIT
CACHE=""; [ -n "${KH_CACHE:-}" ] && CACHE="export TT_METAL_CACHE=$KH_CACHE;"
RC=0; MAXL=0; CONTAM=false
run_once() { # run_once <label> <timeout_s> <grep> <env assignments...> -- <python args...>: one attempt; RC = the cell's rc, MAXL = the largest load1 sample (every 5 s) while it ran
  local lab=$1 to=$2 g=$3; shift 3; local envs=(); while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
  local lf="$OUT/g2ab2_${STAMP}_$lab.load"; : > "$lf"
  ( while :; do echo "$(date +%s) $(load1)" >> "$lf"; sleep 5; done ) & local sp=$!
  say "cell $lab (timeout ${to}s): ${envs[*]} ${XENV:-} -- $*"
  timeout -s TERM $to $CH run $TASK -- bash -c ". $P/b5/b5-model/p0/p0_tree_env_v1.sh $TREE $BUILT && cd $TREE && $CACHE env TT_METAL_OPERATION_TIMEOUT_SECONDS=120 OMP_NUM_THREADS=1 ${envs[*]} ${XENV:-} taskset -c $TIME_CPUS $PY $*" 2>&1 \
    | grep -v -E "UMD|info +\|" | tee "$OUT/g2ab2_${STAMP}_$lab.log" | grep -E "$g|FATAL|Error|error|Traceback|STUB" | cut -c1-600 | tee -a "$LOG"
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
# the plan-of-record env of every cell (= g2_window_v4.sh): the K-H chunk contract + the h5 verify levers
CHUNK="QWEN4_GDN_COMMIT_WIDE=${QWEN4_GDN_COMMIT_WIDE:-1} QWEN4_GDN_DEPTH_OUT=${QWEN4_GDN_DEPTH_OUT:-1} QWEN4_GDN_DEPTH_IN_ITEMS=${QWEN4_GDN_DEPTH_IN_ITEMS:-1} QWEN4_GDN_TAPS_PACKED=${QWEN4_GDN_TAPS_PACKED:-1} QWEN4_GDN_OUTLINE=${QWEN4_GDN_OUTLINE:-1} QWEN4_GDN_CHUNK_OPT=${QWEN4_GDN_CHUNK_OPT:-127} QWEN4_GDN_FILL_UNROLL=${QWEN4_GDN_FILL_UNROLL:-1}"
W="QWEN4_WIDE=8 QWEN4_WIDE_WIDTHS=8 QWEN4_QSA_INDEX_K2=1 QWEN4_DFL_TAPS=1 QWEN4_WIDE_GDN=chunk $CHUNK QWEN4_V2_READ0=$READ0 QWEN4_WIDE_FEED=dev QWEN4_WIDE_PLE_BATCH=1 QWEN4_WIDE_COMMIT_BATCH=1"
GREP='^\{"ev": "(built|batch|ids_ref|verdict|contamination)"|prefill|STUB|mesh drafter'
files() { J=$OUT/g2ab2_${STAMP}_$1.jsonl; R=$OUT/g2ab2_${STAMP}_$1_rounds.jsonl; PR=$OUT/g2ab2_${STAMP}_$1_probe.jsonl; }
COMMON="--ring prefill --cold-quartets 0 --ti-dir $OUT/no_ti --token-gate info --al-gate 0 --trace-mb $TRACE_MB"
ANYRC=0
docell() { # docell <label>
  local lab=$1 a e=""; files $lab
  case $lab in
    stub_short) a="--stub zero --prompt-len 64 --quartets $SQ --new-tokens $SNEW --context $CTX";;
    stub_g1cfg) a="--stub zero --prompt-len 64 --quartets $SQ --new-tokens $SNEW --context 8192 --torch-threads 4"; e="OMP_NUM_THREADS=4";;
    idle_short) a="--stub zero --gap-ms $GAP_MS --prompt-len 64 --quartets $SQ --new-tokens $SNEW --context $CTX";;
    spin_short) a="--stub zero --gap-ms $GAP_MS --gap-spin --prompt-len 64 --quartets $SQ --new-tokens $SNEW --context $CTX";;
    real_short) a="--stub none --trace-draft --prompt-len 64 --quartets $SQ --new-tokens $SNEW --context $CTX";;
    stub_long)  a="--stub replay --kinds agentx --quartets $LQ --new-tokens 128 --context $CTX --ids-ref $MAIN_IDS --acc-ref $MAIN_ROUNDS --tokens-ref $MAIN_IDS";;
    idle_long)  a="--stub replay --gap-ms $GAP_MS --kinds agentx --quartets $LQ --new-tokens 128 --context $CTX --ids-ref $MAIN_IDS --acc-ref $MAIN_ROUNDS --tokens-ref $MAIN_IDS";;
    *) say "unknown cell $lab"; return 2;;
  esac
  cell $lab 1800 "$GREP" "$J" $W $e -- $RUNNER --g2-dir $G2DIR $a $COMMON --out $J --rounds-out $R --probe-out $PR
  local rc=$?; say "$lab rc=$rc"; [ $rc -ne 0 ] && ANYRC=2; return 0
}
for lab in $CELLS; do
  docell $lab
  if [ "$lab" = stub_short ] && ! echo " $CELLS " | grep -q " stub_g1cfg "; then
    files stub_short; m=$($PY $RUNNER median "$R" 2>/dev/null | tail -n1); g=$($PY -c "import sys; sys.path.insert(0,'$HERE'); import g2_ab_run_v2 as m; print(m.V1.g1_launch_read())" 2>/dev/null | tail -n1)
    say "stub_short verify median $m ms vs G1 launch_read $g ms (margin $G1MARGIN)"
    if [ -n "$m" ] && [ -n "$g" ] && [ "$m" != nan ] && over $m $(awk "BEGIN{print $g + $G1MARGIN}"); then say "stub_short is above G1 + $G1MARGIN ms: the harness / config is in play, running stub_g1cfg"; docell stub_g1cfg; fi
  fi
done
say "table (g2_ab_run_v2.py report):"; $PY $RUNNER report --dir $OUT --stamp $STAMP --json $OUT/g2ab2_${STAMP}_report.json 2>&1 | tee -a "$LOG"
rc=$ANYRC; [ "$CONTAM" = true ] && [ $rc -eq 0 ] && { say "timing CONTAMINATED after the rerun (max load1 > $LOAD_MAX): the table stands only as a ranking"; rc=5; }
say "G2 A/B v2 done rc=$rc (report $OUT/g2ab2_${STAMP}_report.json)"
$P/bin/receipt.sh "$TREE" "$OUT/g2ab2_${STAMP}_report.json" "bash g2_ab_v2.sh (D-740 follow-up: G2 verify offset A/B, idle gap)" 2>/dev/null
exit $rc
