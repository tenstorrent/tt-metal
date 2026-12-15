#!/bin/bash
# G2 chip window v6 (D-749 drafter optimisation): v5 + (a) the drafter FLAGS selectable per run through the env QWEN4_DRAFT_FUSED (g2_run.py --fused default; e.g. XENV="QWEN4_DRAFT_MERGE=dev QWEN4_DRAFT_FUSED=v3,stage_pack,host_lean":
#   R-T1 packed per-round staging + lean host tables, bit-equal; v3,attn_decode = R2 flash-decode SDPA (PCC-gated, AL gate in the loop)), (b) LOAD_MAX 5.5 by default (the cells' own threads + the foreign 1-core job already put load1 near 5) and RERUN 0 by default
#   (a contaminated cell is FLAGGED in its contamination record and in the verdict line, never rerun-looped), (c) TREE default wt/qwen4_wide_g2c (g2b + the D-749 flags; same cells, same exits).  Preflight: the tree must hold stage_pack (dflash2f.py) and QWEN4_DRAFT_FUSED (g2_run.py).
#   queue: demo_runs/queue_g2v6.sh / queue_g2v6chain.sh (R0 cal window -> baseline dev -> packed flag alone, rounds cmp).  Everything below is v5's header (same cells).
# G2 chip window v5 (D-738 / D-742: v4 + the device merge v3; same cells; K-H h5 33b192f7159 + K-E; K-H h5 33b192f7159 + K-E): the REAL Dflash2 drafter in the K-H wide verify loop of the PLAN OF RECORD, as the MESH drafter (``g2_run.py --drafter mesh``: ONE SPMD draft rank on the verify model's OWN 1 x 4 MeshDevice,
# 12 ring all-reduces per round, per-chip top-16 + a host merge, traces A / B; measured D = 5.02 ms traced in ke_ge4 17:50Z, AL 3.215 = CPU).  Verify side: chunked GDN kernel (real), QWEN4_WIDE_PLE_BATCH=1, QWEN4_WIDE_COMMIT_BATCH=1, QWEN4_WIDE_FEED=dev,
# QWEN4_V2_READ0=8, B = 4, W = 8 (K = 7), real text (g0/ti_prompts_v1.json, AgentX quartets).  NO child submesh, so no second MeshDevice on a hardware CQ (v2's lockstep drafter had that hazard and costs ~13 ms).  NOT RUN by the builder; the coordinator
# schedules it.  4 chips (claim kh-g2v6 on 0 1 2 3).
# v5 = v4 with the DEVICE MERGE v3 (ttnn/draft/devmerge.py, commit 0d555c9f3ee) selectable per run: XENV="QWEN4_DRAFT_MERGE=check" (device merge computed in trace A next to the host merge, compared EVERY round: merge_mismatch / merge_diff in the verdict;
#   smoke_trace and main fail on a mismatch) or XENV="QWEN4_DRAFT_MERGE=dev" (trace A ends with trace B's inputs, no host round trip: the D measurement).  v1 of the merge carried the global id in a 16-bit key field (silicon check 19:08Z: ids > 65535 saturated
#   to 65535, vocab 248320 = 4 x 62080); v3 carries ids in fp32 / uint32 only (ttsim gate with ids > 65535 on every chip + a u16-saturating mutant).  Preflight: the tree must hold devmerge v3 (sort_by_id / gather) and DeviceMerge's id guard.
#   bash g2_window_v6.sh   cells: smoke (mesh, eager drafter; 2 quartets = 2 batches on a SMOKE_LAYERS-layer model) -> smoke_trace (the same with the TRACED drafter + tt-metal's trace-allocation tracker ON; must equal the eager cell round by round)
#                          -> main (model boot + 15 AgentX quartets x 128 tokens + 4 cold-ring re-runs, traced mesh drafter) -> [main_eager: only if main's pooled AL is below the gate with the traced drafter]
#                          -> ref (PLE_BATCH=0 + COMMIT_BATCH=0 on REFQ quartets: ids of the batched passes vs the per-call ones, informational)
#   TREE=/home/ttuser/ssinghal/wt/qwen4_wide_g2c bash $TREE/models/demos/blackhole/qwen4_35b_a3b/tests/perf/wide/g2_window_v6.sh        (queue: demo_runs/queue_g2v6.sh)
# CAPTURE ORDER (the load_ring bug class, reviewed D-738): the model captures its traces in its first decode rounds (generate_wide runs the prefill rounds eager); the drafter captures AFTER them (``--draft-warm`` default = the prefill rounds of the first batch +
#   12 decode rounds, g2_run.draft_warm) and allocates nothing that outlives its capture: every tensor it holds across a replay (rings, tables, top-16 / candidate / index buffers, and since D-738 the proposals' ``words``) is allocated at build, before the model's first
#   capture; the taps are the model's own persistent slots written in place; the next batch's reset is in place.  tt-metal's tracker (TT_METAL_TRACE_ALLOC_TRACKING=1) flags ANY buffer allocated after a capture and alive at that trace's replay (it does not check
#   addresses) and RAISES.  v3's smoke_trace died on it inside the VERIFY MODEL's own first replay: the 3 buffers were the model's (head stage: the eager candidate row ``self._cand`` [1,1,32,64] from model.py:483 candidate_gather, ``self.R_head`` [1,4,32,2048] from
#   hc_program.allocate in the head capture, ``self._traces[('B', 8, None)][1]`` [1,1,32,64]), allocated after the capture of the stage variants captured before the head stage and rewritten by the head replay before anything reads them (K-H's audit-2 F2 'pre-existing').
#   v4 (draft/trackernotes.py): the tracker is a REPORT with owners, it never raises: every flagged replay is classified from its allocation stack + referrer names; HAZARD = a buffer of the drafter's code (ttnn/draft/) or of the loop glue alive at any replay, or any buffer
#   alive at a DRAFTER replay that is not one of those three by-design model holders; the model's own = 'known' (printed as 'TRACKER known', never a failure).  The log names every offender (op, code site, holding names): 'TRACKER HAZARD ...'.  smoke_trace fails only on a hazard.
#   Trace region: TRACE_MB = 1024 (the model's 768 + ke_ge4's 256 for A / B).
#   SMOKE_NEW (160) tokens guarantee >= 12 decode rounds even at AL 8, so the traced drafter captures in batch 0 and replays through batch 1.  The smoke model has SMOKE_LAYERS (4) layers: the second batch, the order and the tracker are layer-count independent; the L1 / DRAM footprint of 40 layers next to the drafter is first exercised by main (its first drafter step is in prefill round 0: an
#   error there is immediate, not at the end of the window).
# WHAT IS MEASURED: in-loop AL on real text, the drafter's D (``draft_ms`` and its split: A enqueue / read / cpu merge / stage / B enqueue), the loop wall, round, tok/s/user (pooled / per lane), the cold-ring loss, ids vs the serial path (informational), PROJECTED tok/s/user at D
#   = 5.04 (measured) and 3.315 (one-rank bound, unreachable).
# Cells:  main         g2_run.py (ONE process, one model boot): the plan env, ring prefill, 15 AgentX quartets, the cold-ring re-run of COLD (4) of them; --token-gate info (TI arm A = serial AR decode: ids vs serial are REPORTED, not gated), --tokens-out.
#         main_eager   (only when main ran with the traced drafter and its pooled AL is below the gate (rc 1)): the first EQ (4) quartets with the eager drafter: separates "the traced drafter is wrong" from "the loop is wrong".
#         ref          g2_run.py with QWEN4_WIDE_PLE_BATCH=0 QWEN4_WIDE_COMMIT_BATCH=0 (everything else equal, same drafter mode) on the first REFQ (2) quartets, --tokens-ref main's ids: informational.
# smoke gates: smoke = rc 0 with a verdict (STOPS the window, exit 7); smoke_trace = rc 0, no trace_error, 0 tracker HAZARDS (named in the log), ids == the eager cell, adv / acc of every round == the eager cell (g2_report_v2.py cmp): a failure turns TRACE_DRAFT off (main runs the
#   EAGER mesh drafter: D ~14 ms, AL / ids still valid) unless SMOKE_STOP=1 (then exit 7).
# env:  TREE (default wt/qwen4_wide_g2c), BUILT, KH_CACHE=<warm TT_METAL_CACHE: a cold chunked boot is 47-75 min>, QUARTETS (default all 15), KINDS (agentx), NEW (128), COLD (4), TRACE_DRAFT=1|0 (default 1), TRACE_MB (1024 traced / 768 eager),
#       SMOKE_LAYERS=4, SMOKE_NEW=160, REF=1|0, REFQ=2, EQ=4, READ0=8, XENV="A=1 B=0" (extra env of every cell), TI_DIR (default dfl_ka/ti), TIME_CPUS=0-3 (the CPU rule), LOAD_MAX=5.5, RERUN=0 (v6 defaults), QUIET_WAIT=600, CLAIM_MIN=180, FORCE=1 (start at load1 > LOAD_MAX).
# Load guard: preflight load1 <= LOAD_MAX (else exit 3); every cell samples load1 every 5 s: a cell that COMPLETED (rc 0 / 1) with max load1 > LOAD_MAX is rerun ONCE when the box is quiet (<= 4, up to QUIET_WAIT s); still contaminated -> exit 5.
# exit: 0 PASS | 1 pooled AL below the gate (3.0) | 2 the run crashed | 3 preflight / load / no claim (RETRYABLE: queue_g2v6.sh retries it) | 5 timing contaminated after the rerun | 6 main PASSED but with the eager drafter (smoke_trace failed) | 7 the smoke failed (not retried) | 124 a cell timed out | other = the cell's rc
# Do not edit while it runs (fixes go in g2_window_v6.sh).
P=${P:-/home/ttuser/ssinghal/qwen4_program}; CH=${CH:-$P/bin/chips.sh}; TREE=${TREE:-/home/ttuser/ssinghal/wt/qwen4_wide_g2c}; BUILT=${BUILT:-/home/ttuser/ssinghal/wt/qwen4_merged_build}
PY=${PY:-/home/ttuser/ssinghal/main/tt-metal/python_env/bin/python}; TASK=kh-g2v6; T=models/demos/blackhole/qwen4_35b_a3b
NEW=${NEW:-128}; COLD=${COLD:-4}; KINDS=${KINDS-agentx}; TI_DIR=${TI_DIR:-$P/dfl_ka/ti}; TRACE_DRAFT=${TRACE_DRAFT:-1}; REF=${REF:-1}; REFQ=${REFQ:-2}; EQ=${EQ:-4}; READ0=${READ0:-8}; SMOKE_LAYERS=${SMOKE_LAYERS:-4}; SMOKE_NEW=${SMOKE_NEW:-160}
TIME_CPUS=${TIME_CPUS:-0-3}; LOAD_MAX=${LOAD_MAX:-5.5}; RERUN=${RERUN:-0}; QUIET_WAIT=${QUIET_WAIT:-600}; CLAIM_MIN=${CLAIM_MIN:-180}
OUT=${OUT:-$P/dfl_kh/g2}; mkdir -p "$OUT"; STAMP=$(date -u +%m%d_%H%MZ); LOG=$OUT/window_v6_$STAMP.log; IDS=$OUT/g2v6_${STAMP}_ids.json
say() { echo "$(date -u +%H:%M:%SZ) $*" | tee -a "$LOG"; }
load1() { cut -d' ' -f1 /proc/loadavg; }
over() { awk "BEGIN{exit !($1 > $2)}"; }   # over <a> <b>: a > b
for f in tests/perf/wide/g2_run.py tests/perf/wide/g2_report_v2.py ttnn/draft/mesh.py ttnn/draft/drafter.py ttnn/hc_taps.py ttnn/mtp_wide.py ttnn/wide_feed.py ttnn/wide_feed_dev.py ttnn/wide_ple_batch.py; do
  [ -f "$TREE/$T/$f" ] || { say "PREFLIGHT: $TREE/$T/$f missing (wrong TREE: needs the h5 line (qwen4-wide-ple-batch-v5) merged with qwen4-dfl-ke = ssinghal/qwen4-wide-g2b)"; exit 3; }
done
grep -q "QWEN4_WIDE_GDN" "$TREE/$T/ttnn/mtp_wide.py" && grep -q "QWEN4_GDN_CHUNK_REAL" "$TREE/$T/ttnn/dfl/chunk_plan.py" || { say "PREFLIGHT: $TREE has no K-A chunk wiring / real kernel (QWEN4_WIDE_GDN in mtp_wide.py, QWEN4_GDN_CHUNK_REAL in dfl/chunk_plan.py)"; exit 3; }
grep -q "QWEN4_WIDE_PLE_BATCH" "$TREE/$T/ttnn/wide_feed.py" && grep -q "QWEN4_WIDE_COMMIT_BATCH" "$TREE/$T/ttnn/wide_feed.py" && grep -q "def wide_read0" "$TREE/$T/ttnn/mtp_wide.py" || { say "PREFLIGHT: $TREE has no QWEN4_WIDE_PLE_BATCH (wide_feed.py) / wide_read0 (mtp_wide.py): not the h5 line"; exit 3; }
grep -q "def draft_warm" "$TREE/$T/tests/perf/wide/g2_run.py" && grep -q "self.words\[k\]" "$TREE/$T/ttnn/draft/mesh.py" || { say "PREFLIGHT: $TREE has no g2_run.draft_warm / persistent MeshDrafter.words (D-738: not the g2b line)"; exit 3; }
grep -q "sort_by_id" "$TREE/$T/ttnn/draft/devmerge.py" && grep -q "ttnn.gather(vals_in" "$TREE/$T/ttnn/draft/devmerge.py" && grep -q "per > 65535" "$TREE/$T/ttnn/draft/devmerge.py" || { say "PREFLIGHT: $TREE has no devmerge v3 (ids >= 65536 fix, commit 0d555c9f3ee): the 16-bit-id-field merge fails on silicon"; exit 3; }
grep -q "stage_pack" "$TREE/$T/ttnn/draft/dflash2f.py" && grep -q "QWEN4_DRAFT_FUSED" "$TREE/$T/tests/perf/wide/g2_run.py" || { say "PREFLIGHT: $TREE has no stage_pack (dflash2f.py) / QWEN4_DRAFT_FUSED (g2_run.py): not the g2c line (D-749)"; exit 3; }
[ -s "$P/g0/ti_prompts_v1.json" ] && (cd "$P/g0" && sha256sum -c ti_prompts_v1.sha256 >/dev/null 2>&1) || { say "PREFLIGHT: g0/ti_prompts_v1.json missing or its sha256 differs (K-A D-726)"; exit 3; }
[ -d "$BUILT/build" ] || { say "PREFLIGHT: $BUILT has no build/ (BUILT is the built tree)"; exit 3; }
[ -z "$(git -C "$TREE" status --porcelain --untracked-files=no 2>/dev/null)" ] || say "WARN: $TREE has uncommitted changes"
TIREF="no (no TI token comparison)"; [ -s "$TI_DIR/arm_a.json" ] && [ -s "$TI_DIR/arm_b.json" ] && TIREF="yes ($TI_DIR)"
L1=$(load1); say "G2 v6: tree=$TREE ($(git -C "$TREE" rev-parse --short HEAD 2>/dev/null)) built=$BUILT kinds='$KINDS' quartets=${QUARTETS:-all} new=$NEW cold=$COLD trace_draft=$TRACE_DRAFT ref=$REF/$REFQ read0=$READ0 ti_refs=$TIREF cpus=$TIME_CPUS load1=$L1"
if over $L1 $LOAD_MAX && [ "${FORCE:-0}" != 1 ]; then say "PREFLIGHT: load1 $L1 > $LOAD_MAX contaminates the timing (FORCE=1 to run anyway)"; exit 3; fi
$CH acquire $TASK $CLAIM_MIN 0 1 2 3 | tee -a "$LOG"; [ "${PIPESTATUS[0]}" = 0 ] || { say "no claim"; exit 3; }
trap '$CH release $TASK | tee -a "$LOG"' EXIT
CACHE=""; [ -n "${KH_CACHE:-}" ] && CACHE="export TT_METAL_CACHE=$KH_CACHE;"
RC=0; MAXL=0
run_once() { # run_once <label> <timeout_s> <grep> <env assignments...> -- <python args...>: one attempt; RC = the cell's rc, MAXL = the largest load1 sample (every 5 s) while it ran
  local lab=$1 to=$2 g=$3; shift 3; local envs=(); while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
  local lf="$OUT/g2v6_${STAMP}_$lab.load"; : > "$lf"
  ( while :; do echo "$(date +%s) $(load1)" >> "$lf"; sleep 5; done ) & local sp=$!
  say "cell $lab (timeout ${to}s): ${envs[*]} ${XENV:-} -- $*"
  timeout -s TERM $to $CH run $TASK -- bash -c ". $P/b5/b5-model/p0/p0_tree_env_v1.sh $TREE $BUILT && cd $TREE && $CACHE env TT_METAL_OPERATION_TIMEOUT_SECONDS=120 OMP_NUM_THREADS=1 ${envs[*]} ${XENV:-} taskset -c $TIME_CPUS $PY $*" 2>&1 \
    | grep -v -E "UMD|info +\|" | tee "$OUT/g2v6_${STAMP}_$lab.log" | grep -E "$g|FATAL|Error|error|Traceback" | cut -c1-600 | tee -a "$LOG"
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
# the plan-of-record env of every g2_run cell: the K-H chunk contract (as g1_window_v6.sh) + the h5 verify levers
CHUNK="QWEN4_GDN_COMMIT_WIDE=${QWEN4_GDN_COMMIT_WIDE:-1} QWEN4_GDN_DEPTH_OUT=${QWEN4_GDN_DEPTH_OUT:-1} QWEN4_GDN_DEPTH_IN_ITEMS=${QWEN4_GDN_DEPTH_IN_ITEMS:-1} QWEN4_GDN_TAPS_PACKED=${QWEN4_GDN_TAPS_PACKED:-1} QWEN4_GDN_OUTLINE=${QWEN4_GDN_OUTLINE:-1} QWEN4_GDN_CHUNK_OPT=${QWEN4_GDN_CHUNK_OPT:-127} QWEN4_GDN_FILL_UNROLL=${QWEN4_GDN_FILL_UNROLL:-1}"
W="QWEN4_WIDE=8 QWEN4_WIDE_WIDTHS=8 QWEN4_QSA_INDEX_K2=1 QWEN4_DFL_TAPS=1 QWEN4_WIDE_GDN=chunk $CHUNK QWEN4_V2_READ0=$READ0 QWEN4_WIDE_FEED=dev"
G=$T/tests/perf/wide/g2_run.py; GREP='^\{"ev": "(built|batch|batch_cold|cold_loss|verdict|ids_ref|contamination)"|prefill|drafter'
args() { # args <jsonl> <rounds jsonl> <quartets> <cold> <extra...>
  local jl=$1 rl=$2 q=$3 cold=$4; shift 4
  local a="--kinds '$KINDS' --new-tokens $NEW --ring prefill --cold-quartets $cold --ti-dir $TI_DIR --out $jl --rounds-out $rl --drafter mesh --trace-mb $TRACE_MB --token-gate info $*"
  [ -n "$q" ] && a="$a --quartets $q"; echo "$a"
}
TRACE_MB=${TRACE_MB:-$([ "$TRACE_DRAFT" = 1 ] && echo 1024 || echo 768)}
SGREP='^\{"ev": "(built|batch|verdict|ids_ref|contamination)"|prefill|drafter|tracker|TRACKER|TRACE_UNSAFE'
SM="--layers $SMOKE_LAYERS --kinds '$KINDS' --quartets 2 --new-tokens $SMOKE_NEW --ring prefill --cold-quartets 0 --ti-dir $TI_DIR --al-gate 0 --token-gate info --drafter mesh"
CHK="$PY $TREE/$T/tests/perf/wide/g2_report_v2.py"
# smoke 1: the eager mesh drafter on the real 1 x 4 ring next to the real (SMOKE_LAYERS-layer) verify model, two batches (the second one resets the lanes / the model in place); a failure STOPS the window
JS=$OUT/g2v6_${STAMP}_smoke.jsonl; RS=$OUT/g2v6_${STAMP}_smoke_rounds.jsonl; IS=$OUT/g2v6_${STAMP}_smoke_ids.json; rm -f "$RS"
cell smoke 1800 "$SGREP" "$JS" $W QWEN4_WIDE_PLE_BATCH=1 QWEN4_WIDE_COMMIT_BATCH=1 -- $G $SM --trace-mb 768 --out $JS --rounds-out $RS --tokens-out $IS
src=$?; $CHK smokechk "$JS" 2>&1 | tee -a "$LOG"; schk=${PIPESTATUS[0]}
if [ $src -ne 0 ] || [ $schk -ne 0 ]; then say "STOP: the mesh smoke failed (cell rc=$src, check rc=$schk): the 1x4 mesh / taps / mesh drafter / second batch wiring; fix before the boot"; exit 7; fi
if [ "$TRACE_DRAFT" = 1 ]; then
  JT=$OUT/g2v6_${STAMP}_smoke_trace.jsonl; RT=$OUT/g2v6_${STAMP}_smoke_trace_rounds.jsonl; rm -f "$RT"
  cell smoke_trace 1800 "$SGREP" "$JT" $W QWEN4_WIDE_PLE_BATCH=1 QWEN4_WIDE_COMMIT_BATCH=1 TT_METAL_TRACE_ALLOC_TRACKING=1 TT_METAL_TRACE_ALLOC_TRACEBACKS=1 -- $G $SM --trace-mb $TRACE_MB --trace-draft --out $JT --rounds-out $RT --tokens-ref $IS
  trc=$?; $CHK smokechk "$JT" traced 2>&1 | tee -a "$LOG"; tchk=${PIPESTATUS[0]}
  $CHK cmp "$RS" "$RT" 2>&1 | tee -a "$LOG"; tcmp=${PIPESTATUS[0]}
  if [ $trc -ne 0 ] || [ $tchk -ne 0 ] || [ $tcmp -ne 0 ]; then
    say "smoke_trace FAILED (cell rc=$trc, check rc=$tchk, eager-vs-traced rc=$tcmp; the tracker's reports are in the log above)"
    if [ "${SMOKE_STOP:-0}" = 1 ]; then say "STOP (SMOKE_STOP=1): the traced mesh drafter next to the verify model is unsafe"; exit 7; fi
    say "TRACE_DRAFT off: the main cell runs the EAGER mesh drafter (D ~14 ms; AL / ids stay valid)"; TRACE_DRAFT=0; TRACE_MB=768; TRACE_BAD=1
  fi
fi
TD=""; [ "$TRACE_DRAFT" = 1 ] && TD="--trace-draft"
JL=$OUT/g2v6_${STAMP}_main.jsonl; RL=$OUT/g2v6_${STAMP}_main_rounds.jsonl; rm -f "$RL"
cell main 7200 "$GREP" "$JL" $W QWEN4_WIDE_PLE_BATCH=1 QWEN4_WIDE_COMMIT_BATCH=1 -- $G $(args "$JL" "$RL" "${QUARTETS:-}" "$COLD" --tokens-out "$IDS" $TD)
rc=$?; CM=$CONTAM
say "main rc=$rc (traced drafter: $TRACE_DRAFT)"; $PY $TREE/$T/tests/perf/wide/g2_report_v2.py main "$JL" 2>&1 | tee -a "$LOG"
if [ $rc -eq 1 ] && [ "$TRACE_DRAFT" = 1 ]; then
  JE=$OUT/g2v6_${STAMP}_main_eager.jsonl
  say "main: pooled AL below the gate with the TRACED drafter: running the eager drafter on $EQ quartets to tell a wrong trace from a wrong loop"
  cell main_eager 5400 "$GREP" "$JE" $W QWEN4_WIDE_PLE_BATCH=1 QWEN4_WIDE_COMMIT_BATCH=1 -- $G $(args "$JE" "$OUT/g2v6_${STAMP}_main_eager_rounds.jsonl" "$EQ" 0)
  say "main_eager rc=$?"; $PY $TREE/$T/tests/perf/wide/g2_report_v2.py main_eager "$JE" 2>&1 | tee -a "$LOG"
fi
if [ "$REF" = 1 ] && { [ $rc -eq 0 ] || [ $rc -eq 1 ]; } && [ -s "$IDS" ]; then
  JR=$OUT/g2v6_${STAMP}_ref.jsonl
  cell ref 5400 "$GREP" "$JR" $W QWEN4_WIDE_PLE_BATCH=0 QWEN4_WIDE_COMMIT_BATCH=0 -- $G $(args "$JR" "$OUT/g2v6_${STAMP}_ref_rounds.jsonl" "$REFQ" 0 --tokens-ref "$IDS" $TD)
  say "ref (PLE_BATCH=0, COMMIT_BATCH=0) rc=$? (informational)"; $PY $TREE/$T/tests/perf/wide/g2_report_v2.py ref "$JR" 2>&1 | tee -a "$LOG"
fi
[ "$CM" = true ] && [ $rc -eq 0 ] && { say "main: timing CONTAMINATED after the rerun (max load1 > $LOAD_MAX): AL / ids stand, the loop wall does not"; rc=5; }
[ "${TRACE_BAD:-0}" = 1 ] && [ $rc -eq 0 ] && { say "main ran with the EAGER mesh drafter because smoke_trace failed (see above): exit 6"; rc=6; }
say "G2 v6 done rc=$rc (main jsonl $JL; ids $IDS)"
$P/bin/receipt.sh "$TREE" "$JL" "bash g2_window_v6.sh (D-749: h5 + mesh drafter, device merge v3 + drafter flags via XENV)" 2>/dev/null
exit $rc
