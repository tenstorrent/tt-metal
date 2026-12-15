#!/bin/bash
# G2 chip window v2 (D-733; K-H h5 line + K-E): the REAL Dflash2 drafter in the K-H wide verify loop of the PLAN OF RECORD: chunked GDN kernel (real), QWEN4_WIDE_PLE_BATCH=1, QWEN4_WIDE_COMMIT_BATCH=1 (D-737), QWEN4_WIDE_FEED=dev, QWEN4_V2_READ0=8, B = 4, W = 8 (K = 7),
# real text (g0/ti_prompts_v1.json, AgentX quartets), the LOCKSTEP drafter on a 1 x 1 submesh of chip 0 (the other three chips idle during D).  NOT RUN by the builder; the coordinator schedules it.  4 chips (claim kh-g2v2 on 0 1 2 3).
#   bash g2_window_v2.sh              cells: smoke (3 min) -> smoke_trace (3 min, informational) -> main (model boot + 15 AgentX quartets x 128 tokens + 4 cold-ring re-runs) -> [main_eager: only if main's AL is below the gate with the traced drafter]
#                                                              -> ref (PLE_BATCH=0 + COMMIT_BATCH=0 on REFQ quartets: ids of the batched PLE pass vs the per-call one, informational)
#   TREE=/home/ttuser/ssinghal/wt/qwen4_wide_g2b bash $TREE/models/demos/blackhole/qwen4_35b_a3b/tests/perf/wide/g2_window_v2.sh        (queue: demo_runs/queue_g2v2.sh)
# WHAT IS MEASURED, AND WHAT IS NOT (read before quoting a number): the lockstep drafter runs its tp = 4 ranks ONE AFTER THE OTHER on chip 0 (G-E2b's 3.315 ms is ONE tp rank, which does not make proposals on its own: the 12 partial sums need the
#   ring all-reduce).  So the measured ``draft_ms`` is ~4 x 3.3 = ~13 ms [E] (+ the taps hop chip 0 -> host -> submesh ~0.6 ms + the host merge) with TRACE_DRAFT=1, ~45 ms eager, and the loop wall / tok/s/user of this window are the IN-LOOP numbers of THAT drafter,
#   not the production ones.  Every report therefore carries PROJECTED tok/s/user = AL / (loop - draft + D) at D = 3.315 (one rank: an unreachable bound) and D = 5.04 (the MESH drafter, measured traced in ke_ge4 17:50Z, numerics = eager = CPU).
#   What the window settles: no crash, the loop wiring (anchor / ring / DLEN bookkeeping), in-loop AL on real text, the verify side of the plan (PLE_BATCH + dev feed + READ0 + chunk kernel: loop wall, round), per-lane stats, ids vs the serial path.
# Cells:  smoke        g2_smoke.py (tiny tp-4 fixtures on the real ring: ring mesh + create_submesh(1x1) + taps feed): a failure STOPS the window (exit 7).
#         smoke_trace  g2_smoke.py --trace-draft (traced drafter == eager): a failure only turns TRACE_DRAFT off (the main cell then runs eager: D ~45 ms, AL / ids still valid).
#         main         g2_run.py (ONE process, one model boot): the plan env above, ring prefill, 15 AgentX quartets, the cold-ring re-run of COLD (4) of them; --token-gate info (TI arm A = serial AR decode: ids vs serial are REPORTED, not gated), --tokens-out.
#         main_eager   (only when main ran with the traced drafter and its pooled AL is below the gate (rc 1)): the first EQ (4) quartets with the eager drafter: separates "the traced drafter is wrong" from "the loop is wrong".
#         ref          g2_run.py with QWEN4_WIDE_PLE_BATCH=0 QWEN4_WIDE_COMMIT_BATCH=0 (the per-call PLE pass + the where chain; everything else equal, same drafter mode) on the first REFQ (2) quartets, --tokens-ref main's ids: the batched PLE pass must commit the SAME ids (K-H: bit-identical): informational.
# env:  TREE (default wt/qwen4_wide_g2b), BUILT, KH_CACHE=<warm TT_METAL_CACHE: a cold chunked boot is 47-75 min>, QUARTETS (default all 15), KINDS (agentx), NEW (128), COLD (4), TRACE_DRAFT=1|0 (default 1), TRACE_MB (1024 traced / 768 eager),
#       REF=1|0, REFQ=2, EQ=4, READ0=8, XENV="A=1 B=0" (extra env of every cell), TI_DIR (default dfl_ka/ti), TIME_CPUS=0-3 (the CPU rule), LOAD_MAX=4.5, RERUN=1, QUIET_WAIT=600, CLAIM_MIN=180, FORCE=1 (start at load1 > LOAD_MAX).
# Load guard: preflight load1 <= LOAD_MAX (else exit 3); every cell samples load1 every 5 s: a cell that COMPLETED (rc 0 / 1) with max load1 > LOAD_MAX is rerun ONCE when the box is quiet (<= 4, up to QUIET_WAIT s); still contaminated -> exit 5.
# exit: 0 PASS | 1 pooled AL below the gate (3.0) | 2 the run crashed | 3 preflight / load / no claim (RETRYABLE: queue_g2v2.sh retries it) | 5 timing contaminated after the rerun | 7 the smoke failed (not retried) | 124 a cell timed out | other = the cell's rc
# Do not edit while it runs (fixes go in g2_window_v3.sh).
P=${P:-/home/ttuser/ssinghal/qwen4_program}; CH=${CH:-$P/bin/chips.sh}; TREE=${TREE:-/home/ttuser/ssinghal/wt/qwen4_wide_g2b}; BUILT=${BUILT:-/home/ttuser/ssinghal/wt/qwen4_merged_build}
PY=${PY:-/home/ttuser/ssinghal/main/tt-metal/python_env/bin/python}; TASK=kh-g2v2; T=models/demos/blackhole/qwen4_35b_a3b
NEW=${NEW:-128}; COLD=${COLD:-4}; KINDS=${KINDS-agentx}; TI_DIR=${TI_DIR:-$P/dfl_ka/ti}; TRACE_DRAFT=${TRACE_DRAFT:-1}; REF=${REF:-1}; REFQ=${REFQ:-2}; EQ=${EQ:-4}; READ0=${READ0:-8}; QUIESCE=${QUIESCE:-1}; NOQ=""; [ "$QUIESCE" = 1 ] || NOQ="--no-quiesce"
TIME_CPUS=${TIME_CPUS:-0-3}; LOAD_MAX=${LOAD_MAX:-4.5}; RERUN=${RERUN:-1}; QUIET_WAIT=${QUIET_WAIT:-600}; CLAIM_MIN=${CLAIM_MIN:-180}
OUT=${OUT:-$P/dfl_kh/g2}; mkdir -p "$OUT"; STAMP=$(date -u +%m%d_%H%MZ); LOG=$OUT/window_v2_$STAMP.log; IDS=$OUT/g2v2_${STAMP}_ids.json
say() { echo "$(date -u +%H:%M:%SZ) $*" | tee -a "$LOG"; }
load1() { cut -d' ' -f1 /proc/loadavg; }
over() { awk "BEGIN{exit !($1 > $2)}"; }   # over <a> <b>: a > b
for f in tests/perf/wide/g2_run.py tests/perf/wide/g2_report_v2.py tests/g2_smoke.py ttnn/draft/drafter.py ttnn/hc_taps.py ttnn/mtp_wide.py ttnn/wide_feed.py ttnn/wide_feed_dev.py ttnn/wide_ple_batch.py; do
  [ -f "$TREE/$T/$f" ] || { say "PREFLIGHT: $TREE/$T/$f missing (wrong TREE: needs the h5 line (qwen4-wide-ple-batch-v5) merged with qwen4-dfl-ke = ssinghal/qwen4-wide-g2b)"; exit 3; }
done
grep -q "QWEN4_WIDE_GDN" "$TREE/$T/ttnn/mtp_wide.py" && grep -q "QWEN4_GDN_CHUNK_REAL" "$TREE/$T/ttnn/dfl/chunk_plan.py" || { say "PREFLIGHT: $TREE has no K-A chunk wiring / real kernel (QWEN4_WIDE_GDN in mtp_wide.py, QWEN4_GDN_CHUNK_REAL in dfl/chunk_plan.py)"; exit 3; }
grep -q "QWEN4_WIDE_PLE_BATCH" "$TREE/$T/ttnn/wide_feed.py" && grep -q "QWEN4_WIDE_COMMIT_BATCH" "$TREE/$T/ttnn/wide_feed.py" && grep -q "def wide_read0" "$TREE/$T/ttnn/mtp_wide.py" || { say "PREFLIGHT: $TREE has no QWEN4_WIDE_PLE_BATCH (wide_feed.py) / wide_read0 (mtp_wide.py): not the h5 line"; exit 3; }
grep -q "PLAN_ENV" "$TREE/$T/tests/perf/wide/g2_run.py" || { say "PREFLIGHT: $TREE/g2_run.py has no PLAN_ENV (D-733 defaults)"; exit 3; }
[ -s "$P/g0/ti_prompts_v1.json" ] && (cd "$P/g0" && sha256sum -c ti_prompts_v1.sha256 >/dev/null 2>&1) || { say "PREFLIGHT: g0/ti_prompts_v1.json missing or its sha256 differs (K-A D-726)"; exit 3; }
[ -d "$BUILT/build" ] || { say "PREFLIGHT: $BUILT has no build/ (BUILT is the built tree)"; exit 3; }
[ -z "$(git -C "$TREE" status --porcelain --untracked-files=no 2>/dev/null)" ] || say "WARN: $TREE has uncommitted changes"
TIREF="no (no TI token comparison)"; [ -s "$TI_DIR/arm_a.json" ] && [ -s "$TI_DIR/arm_b.json" ] && TIREF="yes ($TI_DIR)"
L1=$(load1); say "G2 v2: tree=$TREE ($(git -C "$TREE" rev-parse --short HEAD 2>/dev/null)) built=$BUILT kinds='$KINDS' quartets=${QUARTETS:-all} new=$NEW cold=$COLD trace_draft=$TRACE_DRAFT ref=$REF/$REFQ read0=$READ0 ti_refs=$TIREF cpus=$TIME_CPUS load1=$L1"
if over $L1 $LOAD_MAX && [ "${FORCE:-0}" != 1 ]; then say "PREFLIGHT: load1 $L1 > $LOAD_MAX contaminates the timing (FORCE=1 to run anyway)"; exit 3; fi
$CH acquire $TASK $CLAIM_MIN 0 1 2 3 | tee -a "$LOG"; [ "${PIPESTATUS[0]}" = 0 ] || { say "no claim"; exit 3; }
trap '$CH release $TASK | tee -a "$LOG"' EXIT
CACHE=""; [ -n "${KH_CACHE:-}" ] && CACHE="export TT_METAL_CACHE=$KH_CACHE;"
RC=0; MAXL=0
run_once() { # run_once <label> <timeout_s> <grep> <env assignments...> -- <python args...>: one attempt; RC = the cell's rc, MAXL = the largest load1 sample (every 5 s) while it ran
  local lab=$1 to=$2 g=$3; shift 3; local envs=(); while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
  local lf="$OUT/g2v2_${STAMP}_$lab.load"; : > "$lf"
  ( while :; do echo "$(date +%s) $(load1)" >> "$lf"; sleep 5; done ) & local sp=$!
  say "cell $lab (timeout ${to}s): ${envs[*]} ${XENV:-} -- $*"
  timeout -s TERM $to $CH run $TASK -- bash -c ". $P/b5/b5-model/p0/p0_tree_env_v1.sh $TREE $BUILT && cd $TREE && $CACHE env TT_METAL_OPERATION_TIMEOUT_SECONDS=120 OMP_NUM_THREADS=1 ${envs[*]} ${XENV:-} taskset -c $TIME_CPUS $PY $*" 2>&1 \
    | grep -v -E "UMD|info +\|" | tee "$OUT/g2v2_${STAMP}_$lab.log" | grep -E "$g|FATAL|Error|error|Traceback" | cut -c1-600 | tee -a "$LOG"
  RC=${PIPESTATUS[0]}; kill $sp 2>/dev/null; wait $sp 2>/dev/null
  MAXL=$(awk 'BEGIN{m=0} {if ($2+0>m) m=$2+0} END{print m}' "$lf"); say "cell $lab rc=$RC max load1 $MAXL ($(wc -l < "$lf") samples)"
}
cell() { # cell <label> <timeout_s> <grep> <jsonl or -> <env...> -- <python args...>: run_once + the load guard (a contaminated cell that COMPLETED (rc 0 / 1) is rerun once, when the box is quiet)
  local lab=$1 to=$2 g=$3 jl=$4; shift 4; local rerun=0 pre first; pre=$(load1)
  [ "$jl" != "-" ] && rm -f "$jl"; run_once "$lab" "$to" "$g" "$@"; local rc=$RC; first=$MAXL
  if { [ $rc -eq 0 ] || [ $rc -eq 1 ]; } && over $MAXL $LOAD_MAX && [ "$RERUN" = 1 ]; then
    say "cell $lab CONTAMINATED (max load1 $MAXL > $LOAD_MAX): rerun once after load1 <= 4 (up to ${QUIET_WAIT}s)"
    [ "$jl" != "-" ] && mv "$jl" "${jl%.jsonl}_try1.jsonl"; local t0=$(date +%s)
    while over $(load1) 4 && [ $(( $(date +%s) - t0 )) -lt $QUIET_WAIT ]; do sleep 20; done
    rerun=1; [ "$jl" != "-" ] && rm -f "$jl"; run_once "$lab" "$to" "$g" "$@"; rc=$RC
  fi
  local c=false; over $MAXL $LOAD_MAX && c=true
  [ "$jl" != "-" ] && echo "{\"ev\": \"contamination\", \"cell\": \"$lab\", \"max_load1\": $MAXL, \"pre_load1\": $pre, \"first_max_load1\": $first, \"limit\": $LOAD_MAX, \"contaminated\": $c, \"rerun\": $([ $rerun = 1 ] && echo true || echo false)}" | tee -a "$jl" | tee -a "$LOG"
  CONTAM=$c; return $rc
}
cell smoke 900 'round [0-9]|SUMMARY' - -- $T/tests/g2_smoke.py --rounds 5 $NOQ || { say "STOP: the 1x4 mesh / submesh / taps-feed smoke failed (rc=$?): fix before the boot"; exit 7; }
if [ "$TRACE_DRAFT" = 1 ]; then
  cell smoke_trace 900 'round [0-9]|traced|SUMMARY|TRACE' - -- $T/tests/g2_smoke.py --trace-draft --rounds 6 $NOQ || { say "smoke_trace failed: TRACE_DRAFT off (the main cell runs the eager drafter)"; TRACE_DRAFT=0; }
fi
TRACE_MB=${TRACE_MB:-$([ "$TRACE_DRAFT" = 1 ] && echo 1024 || echo 768)}
# the plan-of-record env of every g2_run cell: the K-H chunk contract (as g1_window_v5.sh) + the h5 verify levers
CHUNK="QWEN4_GDN_COMMIT_WIDE=${QWEN4_GDN_COMMIT_WIDE:-1} QWEN4_GDN_DEPTH_OUT=${QWEN4_GDN_DEPTH_OUT:-1} QWEN4_GDN_DEPTH_IN_ITEMS=${QWEN4_GDN_DEPTH_IN_ITEMS:-1} QWEN4_GDN_TAPS_PACKED=${QWEN4_GDN_TAPS_PACKED:-1} QWEN4_GDN_OUTLINE=${QWEN4_GDN_OUTLINE:-1} QWEN4_GDN_CHUNK_OPT=${QWEN4_GDN_CHUNK_OPT:-127} QWEN4_GDN_FILL_UNROLL=${QWEN4_GDN_FILL_UNROLL:-1}"
W="QWEN4_WIDE=8 QWEN4_WIDE_WIDTHS=8 QWEN4_QSA_INDEX_K2=1 QWEN4_DFL_TAPS=1 QWEN4_WIDE_GDN=chunk $CHUNK QWEN4_V2_READ0=$READ0 QWEN4_WIDE_FEED=dev"
G=$T/tests/perf/wide/g2_run.py; GREP='^\{"ev": "(built|batch|batch_cold|cold_loss|verdict|ids_ref|contamination)"|prefill|drafter'
args() { # args <jsonl> <rounds jsonl> <quartets> <cold> <extra...>
  local jl=$1 rl=$2 q=$3 cold=$4; shift 4
  local a="--kinds '$KINDS' --new-tokens $NEW --ring prefill --cold-quartets $cold --ti-dir $TI_DIR --out $jl --rounds-out $rl --drafter lockstep --trace-mb $TRACE_MB --token-gate info $NOQ $*"
  [ -n "$q" ] && a="$a --quartets $q"; echo "$a"
}
TD=""; [ "$TRACE_DRAFT" = 1 ] && TD="--trace-draft"
JL=$OUT/g2v2_${STAMP}_main.jsonl; RL=$OUT/g2v2_${STAMP}_main_rounds.jsonl; rm -f "$RL"
cell main 7200 "$GREP" "$JL" $W QWEN4_WIDE_PLE_BATCH=1 QWEN4_WIDE_COMMIT_BATCH=1 -- $G $(args "$JL" "$RL" "${QUARTETS:-}" "$COLD" --tokens-out "$IDS" $TD)
rc=$?; CM=$CONTAM
say "main rc=$rc (traced drafter: $TRACE_DRAFT)"; $PY $TREE/$T/tests/perf/wide/g2_report_v2.py main "$JL" 2>&1 | tee -a "$LOG"
if [ $rc -eq 1 ] && [ "$TRACE_DRAFT" = 1 ]; then
  JE=$OUT/g2v2_${STAMP}_main_eager.jsonl
  say "main: pooled AL below the gate with the TRACED drafter: running the eager drafter on $EQ quartets to tell a wrong trace from a wrong loop"
  cell main_eager 5400 "$GREP" "$JE" $W QWEN4_WIDE_PLE_BATCH=1 QWEN4_WIDE_COMMIT_BATCH=1 -- $G $(args "$JE" "$OUT/g2v2_${STAMP}_main_eager_rounds.jsonl" "$EQ" 0)
  say "main_eager rc=$?"; $PY $TREE/$T/tests/perf/wide/g2_report_v2.py main_eager "$JE" 2>&1 | tee -a "$LOG"
fi
if [ "$REF" = 1 ] && { [ $rc -eq 0 ] || [ $rc -eq 1 ]; } && [ -s "$IDS" ]; then
  JR=$OUT/g2v2_${STAMP}_ref.jsonl
  cell ref 5400 "$GREP" "$JR" $W QWEN4_WIDE_PLE_BATCH=0 QWEN4_WIDE_COMMIT_BATCH=0 -- $G $(args "$JR" "$OUT/g2v2_${STAMP}_ref_rounds.jsonl" "$REFQ" 0 --tokens-ref "$IDS" $TD)
  say "ref (PLE_BATCH=0, COMMIT_BATCH=0) rc=$? (informational)"; $PY $TREE/$T/tests/perf/wide/g2_report_v2.py ref "$JR" 2>&1 | tee -a "$LOG"
fi
[ "$CM" = true ] && [ $rc -eq 0 ] && { say "main: timing CONTAMINATED after the rerun (max load1 > $LOAD_MAX): AL / ids stand, the loop wall does not"; rc=5; }
say "G2 v2 done rc=$rc (main jsonl $JL; ids $IDS)"
$P/bin/receipt.sh "$TREE" "$JL" "bash g2_window_v2.sh (D-733 plan of record: h5 + lockstep drafter)" 2>/dev/null
exit $rc
