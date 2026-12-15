#!/bin/bash
# G2 chip window (K-H + K-E): the REAL on-device Dflash2 drafter in the K-H wide verify loop (g2_run.py).  NOT RUN by the builder; the coordinator schedules it.  4 chips (acquire kh-g2 ... 0 1 2 3), load1 <= 4, ~150 min claim.
#   bash g2_window.sh                 cells: smoke (3 min) -> smoke_trace (3 min, informational) -> main (model boot + 15 AgentX quartets x 128 tokens + the cold-ring re-run of 4 of them)
#   env: TREE=<worktree> (default wt/qwen4_wide_g2 = K-H host-feed + K-A real chunked kernel + K-E fused drafter), BUILT=<built tree>, KH_CACHE=<dir> (a warm TT_METAL_CACHE: a cold boot of the chunked build is 47-75 min),
#        QUARTETS=<n> (default all 15 of --kinds agentx), KINDS=agentx|gsm8k|code|long-context|"" (all), NEW=<new tokens, default 128>, COLD=<quartets re-run with the cold ring, default 4>, RING=prefill|cold (main pass),
#        DRAFTER=mesh (K-E phase 3: the MESH drafter, see below; default lockstep), TRACE_MB=<model trace region MB, default 768; 1024 with DRAFTER=mesh TRACE_DRAFT=1>,
#        TRACE_DRAFT=1 (capture the drafter's append + block as ONE trace [mesh: A = append .. top-16 and B = codebook rows .. walk]; the smoke_trace cell must have passed), TI_DIR=<K-A's arm_a.json / arm_b.json dir> (default dfl_ka/ti: the token gate runs only if both exist), FORCE=1 (load1 > 4)
# HOW THE DRAFT RANK RUNS (decision for this window, state of K-E phase 2): the drafter is LockstepDrafter: its tp = 4 ranks (DraftFused, v3 default config) run ONE AFTER THE OTHER on a 1 x 1 submesh of chip 0 (the other three
#   chips idle during D); the five tap slots go chip 0 -> host -> submesh each round (~0.6 ms).  So the measured D (``draft_ms`` = enqueue + wait, per round) is ~tp x the per-rank figure and the loop wall (round = verify + commit +
#   draft + host, D and verify serialized on the one mesh) is NOT the production number.  What G2 settles here: no crash, the loop wiring, AL on real text (AgentX pooled >= 3.0), tokens == K-A's TI arm A/B stream, the cold-ring loss.
#   The production timing = G-E2b PAR (one rank per chip, 3.32 ms) + the tp all-reduce: the MESH drafter (rank r on chip r, ttnn all-reduce on the ring, device top-k merge) is K-E phase 3 (needs the coordinator's go);
#   tok/s/user for it is projected, not measured: round_prod ~ loop_ms - draft_ms + D_par.
# DRAFTER=mesh (g2_run.py --drafter mesh, K-E phase 3; wants a passed ke_ge4_window.sh first): ONE SPMD drafter rank object on the model's OWN 1 x 4 ring (rank r on chip r, ttnn.all_reduce on the ring, no submesh, taps = the K-G slots consumed on device,
#   the model's embedding table shared, per-chip top-16 + one small host merge per round): the measured ``draft_ms`` is then the production D (target <= 3.5 ms; verify and draft still serialize on the one mesh). The smoke cell is
#   tests/mesh_drafter_sim.py --mode mesh4 (tiny tp-4 fixture on the real ring: SPMD drafter vs the lockstep reference, ~3 min) instead of g2_smoke.py's submesh feed; smoke_trace = the same with --trace.
# Cells:  smoke        g2_smoke.py: the ring mesh + create_submesh(1x1) + hc_taps.Taps (replicated slots) + SubmeshTapsFeed + two tiny tp-4 drafters: the feed path equals the direct one bit for bit.  A failure STOPS the window (3).
#         smoke_trace  g2_smoke.py --trace-draft: the traced drafter (append + block in one trace) equals the eager one; a failure only turns TRACE_DRAFT off.
#         main         g2_run.py (one process, one model boot): QWEN4_WIDE=8 QWEN4_WIDE_GDN=chunk QWEN4_GDN_COMMIT_WIDE=1 (TI arm B's env), ring prefill (the prompt's own verify rounds fill the draft ring), per-batch records
#                      (draft / verify / commit / host ms, AL, tok/s/user), per-round records ($OUT/g2_rounds.jsonl), cold-ring pass, the verdict line.
# exit: 0 PASS | 1 pooled AL below the gate (3.0) | 2 the run crashed | 3 preflight / smoke / no claim | 4 a token gate failed | 124 a cell timed out.   Do not edit while it runs (fixes go in g2_window_v2.sh).
P=${P:-/home/ttuser/ssinghal/qwen4_program}; CH=${CH:-$P/bin/chips.sh}; TREE=${TREE:-/home/ttuser/ssinghal/wt/qwen4_wide_g2}; BUILT=${BUILT:-/home/ttuser/ssinghal/wt/qwen4_merged_build}
PY=${PY:-/home/ttuser/ssinghal/main/tt-metal/python_env/bin/python}; TASK=kh-g2; T=models/demos/blackhole/qwen4_35b_a3b
NEW=${NEW:-128}; COLD=${COLD:-4}; RING=${RING:-prefill}; KINDS=${KINDS-agentx}; TI_DIR=${TI_DIR:-$P/dfl_ka/ti}; TRACE_DRAFT=${TRACE_DRAFT:-0}; DRAFTER=${DRAFTER:-lockstep}; TRACE_MB=${TRACE_MB:-768}
[ "$DRAFTER" = lockstep ] || [ "$DRAFTER" = mesh ] || { echo "DRAFTER must be lockstep|mesh"; exit 3; }
OUT=${OUT:-$P/dfl_kh/g2}; mkdir -p "$OUT"; STAMP=$(date -u +%m%d_%H%MZ); LOG=$OUT/window_$STAMP.log; JL=$OUT/g2_$STAMP.jsonl; RL=$OUT/g2_rounds_$STAMP.jsonl
say() { echo "$(date -u +%H:%M:%SZ) $*" | tee -a "$LOG"; }
for f in tests/perf/wide/g2_run.py tests/g2_smoke.py tests/mesh_drafter_sim.py ttnn/draft/drafter.py ttnn/draft/mesh.py ttnn/hc_taps.py ttnn/mtp_wide.py; do
  [ -f "$TREE/$T/$f" ] || { say "PREFLIGHT: $TREE/$T/$f missing (wrong TREE: needs the merge of qwen4-wide-hostfeed-ka and qwen4-dfl-ke)"; exit 3; }
done
grep -q "QWEN4_WIDE_GDN" "$TREE/$T/ttnn/mtp_wide.py" || { say "PREFLIGHT: $TREE has no K-A chunk wiring (QWEN4_WIDE_GDN not in mtp_wide.py)"; exit 3; }
[ -s "$P/g0/ti_prompts_v1.json" ] && (cd "$P/g0" && sha256sum -c ti_prompts_v1.sha256 >/dev/null 2>&1) || { say "PREFLIGHT: g0/ti_prompts_v1.json missing or its sha256 differs (K-A D-726)"; exit 3; }
[ -d "$BUILT/build" ] || { say "PREFLIGHT: $BUILT has no build/ (BUILT is the built tree)"; exit 3; }
[ -z "$(git -C "$TREE" status --porcelain --untracked-files=no 2>/dev/null)" ] || say "WARN: $TREE has uncommitted changes"
TIREF="no (the token gate is skipped)"; [ -s "$TI_DIR/arm_a.json" ] && [ -s "$TI_DIR/arm_b.json" ] && TIREF="yes ($TI_DIR)"
L1=$(cut -d' ' -f1 /proc/loadavg); say "G2: tree=$TREE ($(git -C "$TREE" rev-parse --short HEAD 2>/dev/null)) built=$BUILT kinds='$KINDS' quartets=${QUARTETS:-all} new=$NEW ring=$RING cold=$COLD drafter=$DRAFTER trace_draft=$TRACE_DRAFT trace_mb=$TRACE_MB ti_refs=$TIREF load1=$L1"
if awk "BEGIN{exit !($L1 > 4)}" && [ "${FORCE:-0}" != 1 ]; then say "PREFLIGHT: load1 $L1 > 4 contaminates the timing (FORCE=1 to run anyway)"; exit 3; fi
$CH acquire $TASK 150 0 1 2 3 | tee -a "$LOG"; [ "${PIPESTATUS[0]}" = 0 ] || { say "no claim"; exit 3; }
trap '$CH release $TASK | tee -a "$LOG"' EXIT
CACHE=""; [ -n "${KH_CACHE:-}" ] && CACHE="export TT_METAL_CACHE=$KH_CACHE;"
cell() { # cell <label> <timeout_s> <grep> <env assignments...> -- <python args...>
  local lab=$1 to=$2 g=$3; shift 3; local envs=(); while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
  say "cell $lab (timeout ${to}s): ${envs[*]} -- $*"
  timeout -s TERM $to $CH run $TASK -- bash -c ". $P/b5/b5-model/p0/p0_tree_env_v1.sh $TREE $BUILT && cd $TREE && $CACHE env TT_METAL_OPERATION_TIMEOUT_SECONDS=120 OMP_NUM_THREADS=1 ${envs[*]} taskset -c 0-3 $PY $*" 2>&1 \
    | grep -v -E "UMD|info +\|" | tee "$OUT/${lab}_$STAMP.log" | grep -E "$g|FATAL|Error|error|Traceback" | cut -c1-600 | tee -a "$LOG"
  local rc=${PIPESTATUS[0]}; say "cell $lab rc=$rc"; return $rc
}
if [ "$DRAFTER" = mesh ]; then
  cell smoke 900 'round [0-9]|SUMMARY' -- $T/tests/mesh_drafter_sim.py --mode mesh4 --rounds 4 || { say "STOP: the mesh drafter smoke failed on the real ring (rc=$?): fix before the 60 min boot"; exit 3; }
  if [ "$TRACE_DRAFT" = 1 ]; then
    cell smoke_trace 900 'round [0-9]|SUMMARY|TRACE' -- $T/tests/mesh_drafter_sim.py --mode mesh4 --rounds 8 --k 7 --trace || { say "smoke_trace failed: TRACE_DRAFT off"; TRACE_DRAFT=0; }
  fi
else
  cell smoke 900 'round [0-9]|SUMMARY' -- $T/tests/g2_smoke.py --rounds 5 || { say "STOP: the 1x4 mesh / submesh / taps-feed smoke failed (rc=$?): fix before the 60 min boot"; exit 3; }
  if [ "$TRACE_DRAFT" = 1 ]; then
    cell smoke_trace 900 'round [0-9]|traced|SUMMARY' -- $T/tests/g2_smoke.py --trace-draft --rounds 6 || { say "smoke_trace failed: TRACE_DRAFT off"; TRACE_DRAFT=0; }
  fi
fi
W="QWEN4_WIDE=8 QWEN4_WIDE_WIDTHS=8 QWEN4_QSA_INDEX_K2=1 QWEN4_DFL_TAPS=1 QWEN4_WIDE_GDN=chunk QWEN4_GDN_COMMIT_WIDE=1 QWEN4_GDN_DEPTH_OUT=1"
ARGS="--kinds '$KINDS' --new-tokens $NEW --ring $RING --cold-quartets $COLD --ti-dir $TI_DIR --out $JL --rounds-out $RL --drafter $DRAFTER --trace-mb $TRACE_MB"
[ -n "${QUARTETS:-}" ] && ARGS="$ARGS --quartets $QUARTETS"; [ "$TRACE_DRAFT" = 1 ] && ARGS="$ARGS --trace-draft"
cell main 7200 '^\{"ev": "(built|batch|batch_cold|cold_loss|verdict)"|prefill|drafter' $W -- $T/tests/perf/wide/g2_run.py $ARGS
rc=$?
say "main rc=$rc"; grep -h '"ev": "verdict"' "$JL" 2>/dev/null | cut -c1-900 | tee -a "$LOG"
$P/bin/receipt.sh "$TREE" "$JL" "bash g2_window.sh (K-H+K-E G2)" 2>/dev/null
exit $rc
