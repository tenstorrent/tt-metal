#!/bin/bash
# G2 CAL window v3 (v2 + the R1 merge-kernel cells: smoke_k, cal_k; D-749 R0 + R-T1 + R2 + R1 + K-S F-8): the DRAFTER-ONLY chip cells, NO model boot, ALL 4 chips, ~45 min in total (v2 + smoke_k ~6 + cal_k ~5; CELLS="k" = ~17 min), ~5-8 min per cell: it measures where the 5 ms of D go, proves the packed staging (R-T1) on the real ring and
# the record carry (snapshot / restore) on the SPMD mesh drafter.  NOT RUN by the builder; the coordinator slots it between chip windows.  Claim ke-cal on 0 1 2 3 (self-claiming: acquires, runs every cell under chips.sh, releases).
#   TREE=/home/ttuser/ssinghal/wt/qwen4_wide_g2c bash $TREE/models/demos/blackhole/qwen4_35b_a3b/tests/perf/wide/g2_cal_v3.sh        (queue: demo_runs/queue_g2cal3.sh)
# CELLS="smoke cal restore" (default all; run a subset to fit a gap between other windows; CELLS="k" = ONLY the R1 cells: smoke_k_check, smoke_k_dev, cal_pack (the stock-merge baseline of the same flags), cal_k).
#   R1 (D-749, flag merge=devk, the draft_merge pack + merge kernels instead of the ~60 stock-op device merge; NOT bit-gated by the stock path but by the host merge): smoke_k_check = mesh_drafter_sim --mode mesh4 --trace --merge checkk (the kernel merge vs the host merge every round: merge_mismatch must be 0),
#   smoke_k_dev = --merge devk (kernel merge feeds trace B; hidden PCC / selector gates of the mesh4 mode), cal_k = draft_stage_cal --merge devk (merge_in_trace_ms vs ke_cal_pack's: the gain). A failing smoke_k only turns cal_k off (K_OK), it does not stop the window.  Cells, in order (a failing smoke STOPS the window, exit 7):
#   smoke    (~6 min)  mesh_drafter_sim.py --mode mesh4 --fused v3,stage_pack,host_lean --ref-fused v3 (eager, 4 rounds) then with --trace --merge dev --k 7 (8 rounds): the packed staging (4 writes + the slices of trace A) on the REAL ring against the stock
#                      staging of the lockstep reference: hidden PCC >= 0.999 / selector bit-equal on shared rows (the mesh4 gates).  The traced one is informational for the flags (a failed capture turns it off) but its numerics are a gate.
#   cal      (~11 min) draft_stage_cal.py twice: ke_cal_pack (--fused v3,stage_pack,host_lean --merge dev) and ke_cal_base (--fused v3 --merge dev): host build_tables / each upload / packed vs stock staging, trace A / B alone, A + B = the device floor
#                      next to the step() D, trace A with and without the device merge (merge_in_trace_ms; v5 chain B measured -0.30 ms for the dev merge where -0.97 was modelled), the merge ops one by one, the AR micros, unpack_round.  JSON g0/ke_cal_<label>.json.
#   restore  (~7 min)  draft_restore_cell.py --trace --merge dev: snapshot_lane at DLEN = P_r, restore_lane into the same lane (rewind) and into a FREE lane (move), replay r2 rounds: proposals bit-equal, record == each chip's own ring, chips 0 == 1 / 2 == 3 / 0 != 2
#                      (two kv heads), DLEN / lo, AL gap <= 2 %.  JSON g0/ke_restore_<label>.json (K-S F-8).
# env: TREE (default wt/qwen4_wide_g2c), BUILT, CELLS, TIME_CPUS=0-3, LOAD_MAX=5.5 (a cell that ran with a higher max load1 is FLAGGED in its line: no rerun), CLAIM_MIN=60, TRACE_MB=256, LABEL (default g2cal_<stamp>).
# exit: 0 all cells ran and their gates hold | 1 a cell's gate failed (the cal cell has none: rc 0 iff it ran) | 3 preflight / no claim (RETRYABLE) | 7 the smoke failed (not retried) | other = the worst cell rc.
# Do not edit while it runs (fixes go in g2_cal_v4.sh).
P=${P:-/home/ttuser/ssinghal/qwen4_program}; CH=${CH:-$P/bin/chips.sh}; TREE=${TREE:-/home/ttuser/ssinghal/wt/qwen4_wide_g2c}; BUILT=${BUILT:-/home/ttuser/ssinghal/wt/qwen4_merged_build}
PY=${PY:-/home/ttuser/ssinghal/main/tt-metal/python_env/bin/python}; TASK=ke-cal; T=models/demos/blackhole/qwen4_35b_a3b/tests
CELLS=${CELLS:-"smoke cal restore"}; TIME_CPUS=${TIME_CPUS:-0-3}; LOAD_MAX=${LOAD_MAX:-5.5}; CLAIM_MIN=${CLAIM_MIN:-60}; TRACE_MB=${TRACE_MB:-256}
STAMP=$(date -u +%m%d_%H%MZ); LABEL=${LABEL:-g2cal_$STAMP}; OUT=${OUT:-$P/demo_runs/$LABEL}; mkdir -p "$OUT"; LOG=$OUT/window.log
say() { echo "$(date -u +%H:%M:%SZ) $*" | tee -a "$LOG"; }
load1() { cut -d' ' -f1 /proc/loadavg; }
over() { awk "BEGIN{exit !($1 > $2)}"; }
for f in tests/perf/draft/draft_stage_cal.py tests/perf/draft/draft_restore_cell.py tests/mesh_drafter_sim.py ttnn/draft/dflash2f.py ttnn/draft/mesh.py ttnn/draft/devmergek.py ttnn/fused/draft_merge/kernels/merge.cpp ttnn/fused/draft_merge/kernels/pack.cpp; do
  [ -f "$TREE/${T%/tests}/$f" ] || { say "PREFLIGHT: $TREE/${T%/tests}/$f missing (wrong TREE: needs wt/qwen4_wide_g2c, commit f622a070d12+)"; exit 3; }
done
grep -q "stage_pack" "$TREE/${T%/tests}/ttnn/draft/dflash2f.py" && grep -q "ref-fused" "$TREE/$T/mesh_drafter_sim.py" || { say "PREFLIGHT: $TREE has no stage_pack (dflash2f.py) / --ref-fused (mesh_drafter_sim.py)"; exit 3; }
[ -d "$BUILT/build" ] || { say "PREFLIGHT: $BUILT has no build/"; exit 3; }
[ -s "$P/g0/draft/config.json" ] || { say "PREFLIGHT: $P/g0/draft/config.json missing (the real draft weights)"; exit 3; }
[ -s "$P/g0/al_A_tapA.json" ] || { say "PREFLIGHT: $P/g0/al_A_tapA.json missing (the restore cell's real trajectories)"; exit 3; }
say "G2 cal v3: tree=$TREE ($(git -C "$TREE" rev-parse --short HEAD 2>/dev/null)) cells='$CELLS' cpus=$TIME_CPUS load1=$(load1) (flag > $LOAD_MAX) out=$OUT"
$CH acquire $TASK $CLAIM_MIN 0 1 2 3 | tee -a "$LOG"; [ "${PIPESTATUS[0]}" = 0 ] || { say "no claim"; exit 3; }
trap '$CH release $TASK | tee -a "$LOG"' EXIT
WORST=0
step() { # step <name> <timeout_s> <grep> -- <python args...>: one cell under the claim; rc recorded in $RC; the max load1 (every 5 s) is printed and flagged
  local n=$1 to=$2 g=$3; shift 4
  local lf="$OUT/$n.load"; : > "$lf"; ( while :; do echo "$(date +%s) $(load1)" >> "$lf"; sleep 5; done ) & local sp=$!
  say "cell $n (timeout ${to}s): $*"
  timeout -s TERM $to $CH run $TASK -- bash -c ". $P/b5/b5-model/p0/p0_tree_env_v1.sh $TREE $BUILT && cd $TREE && env TT_METAL_OPERATION_TIMEOUT_SECONDS=60 OMP_NUM_THREADS=1 taskset -c $TIME_CPUS $PY $*" 2>&1 \
    | grep -v -E "UMD|info +\|" | tee "$OUT/$n.log" | grep -E "$g|FATAL|Error|Traceback" | cut -c1-700 | tee -a "$LOG"
  RC=${PIPESTATUS[0]}; kill $sp 2>/dev/null; wait $sp 2>/dev/null
  local m; m=$(awk 'BEGIN{m=0} {if ($2+0>m) m=$2+0} END{print m}' "$lf"); local fl=""; over $m $LOAD_MAX && fl=" LOAD-FLAGGED (max load1 $m > $LOAD_MAX: timings of this cell are contaminated, numerics stand)"
  say "cell $n rc=$RC max load1 $m$fl"
  [ $RC -gt $WORST ] && WORST=$RC
}
has() { case " $CELLS " in *" $1 "*) return 0;; esac; return 1; }
if has smoke; then
  step smoke 1500 "round|SUMMARY" -- $T/mesh_drafter_sim.py --mode mesh4 --rounds 4 --fused v3,stage_pack,host_lean --ref-fused v3
  [ $RC -eq 0 ] || { say "STOP: the packed staging fails on the real ring (eager): fix before any timing"; exit 7; }
  step smoke_t 1500 "round|SUMMARY|trace" -- $T/mesh_drafter_sim.py --mode mesh4 --rounds 8 --k 7 --trace --merge dev --fused v3,stage_pack,host_lean --ref-fused v3
  [ $RC -eq 0 ] || { say "STOP: the packed staging + device merge fails TRACED on the real ring (or a trace error): see $OUT/smoke_t.log"; exit 7; }
fi
DEC_OK=1
if has smoke; then  # R2 (attn_decode = flash-decode SDPA: NOT bit-equal, PCC-gated): a failure here only turns the R2 timing cell off, it does not stop the window
  step smoke_dec 1500 "round|SUMMARY|trace" -- $T/mesh_drafter_sim.py --mode mesh4 --rounds 8 --k 7 --trace --merge dev --fused v3,stage_pack,host_lean,attn_decode --ref-fused v3
  [ $RC -eq 0 ] || { say "R2: attn_decode FAILS on the real ring (see $OUT/smoke_dec.log): the cal_dec cell is skipped, R2 stays off"; DEC_OK=0; }
fi
K_OK=1
if has smoke || has k; then  # R1: a failure only turns the cal_k cell off
  step smoke_k_check 1500 "round|SUMMARY|trace|merge check" -- $T/mesh_drafter_sim.py --mode mesh4 --rounds 8 --k 7 --trace --merge checkk --fused v3,stage_pack,host_lean --ref-fused v3
  [ $RC -eq 0 ] || { say "R1: the kernel merge FAILS the check against the host merge on the real ring (see $OUT/smoke_k_check.log): cal_k skipped, R1 stays off"; K_OK=0; }
  if [ $K_OK = 1 ]; then
    step smoke_k_dev 1500 "round|SUMMARY|trace" -- $T/mesh_drafter_sim.py --mode mesh4 --rounds 8 --k 7 --trace --merge devk --fused v3,stage_pack,host_lean --ref-fused v3
    [ $RC -eq 0 ] || { say "R1: devk FAILS on the real ring (see $OUT/smoke_k_dev.log): cal_k skipped"; K_OK=0; }
  fi
fi
if has cal || has k; then
  step cal_pack 1500 "SUMMARY|S3|micro|S2" -- $T/perf/draft/draft_stage_cal.py --label ke_${LABEL}_pack --fused v3,stage_pack,host_lean --merge dev --trace-mb $TRACE_MB
  $P/bin/receipt.sh "$TREE" "$P/g0/ke_cal_ke_${LABEL}_pack.json" "bash g2_cal_v3.sh (R0 cal, packed)" 2>/dev/null
fi
if has cal; then
  step cal_base 1500 "SUMMARY|S3|micro|S2" -- $T/perf/draft/draft_stage_cal.py --label ke_${LABEL}_base --fused v3 --merge dev --trace-mb $TRACE_MB
  $P/bin/receipt.sh "$TREE" "$P/g0/ke_cal_ke_${LABEL}_base.json" "bash g2_cal_v3.sh (R0 cal, stock staging)" 2>/dev/null
fi
if (has cal || has k) && [ $K_OK = 1 ]; then  # the R1 gain: the same drafter and flags as ke_cal_pack with the kernel merge (merge_in_trace_ms, A alone, D)
  step cal_k 1500 "SUMMARY|S3|micro|S2" -- $T/perf/draft/draft_stage_cal.py --label ke_${LABEL}_k --fused v3,stage_pack,host_lean --merge devk --trace-mb $TRACE_MB
  $P/bin/receipt.sh "$TREE" "$P/g0/ke_cal_ke_${LABEL}_k.json" "bash g2_cal_v3.sh (R1 cal, merge kernels)" 2>/dev/null
fi
if has cal && [ $DEC_OK = 1 ]; then  # the R2 gain: trace A alone with the flash-decode SDPA vs ke_cal_pack (same drafter, same merge)
  step cal_dec 1500 "SUMMARY|S3|micro|S2" -- $T/perf/draft/draft_stage_cal.py --label ke_${LABEL}_dec --fused v3,stage_pack,host_lean,attn_decode --merge dev --trace-mb $TRACE_MB
  $P/bin/receipt.sh "$TREE" "$P/g0/ke_cal_ke_${LABEL}_dec.json" "bash g2_cal_v3.sh (R2 cal, flash-decode SDPA)" 2>/dev/null
fi
if has restore; then
  step restore 1800 "snapshot|group|SUMMARY" -- $T/perf/draft/draft_restore_cell.py --label ke_${LABEL} --trace --merge dev --trace-mb $TRACE_MB --groups "0,1,2,3"
  $P/bin/receipt.sh "$TREE" "$P/g0/ke_restore_ke_${LABEL}.json" "bash g2_cal_v3.sh (K-S F-8 restore cell)" 2>/dev/null
fi
say "G2 cal v3 done worst rc=$WORST (out $OUT; json: $P/g0/ke_cal_ke_${LABEL}_{pack,base,k,dec}.json, $P/g0/ke_restore_ke_${LABEL}.json)"
exit $WORST
