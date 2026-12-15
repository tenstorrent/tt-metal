#!/bin/bash
# K-D G-D1 window (NOT RUN; coordinator-scheduled, ONE chip, <= 35 min with the stage-0 check): QSA layer time at W = rpu rows per user, 8K context, trace replay, layer-3 weights (``bench_mtp.py``).
#   bin/chips.sh acquire kd-gd1 50 <chip> ; bash tests/perf/qsa/gd1_window.sh ; bin/chips.sh release kd-gd1     (from wt/qwen4_wide_d; the chip is one of 0..3; chips.sh adds the 1x1 mesh descriptor)
# One process per cell, SIGTERM-only timeouts; a non-zero rc STOPS the sequence (report, do not retry).  Cells in priority order: the K2 rpu ladder at B = 4 (2 users per pair), the K0 rpu-2 reference
# (= E2 probe 241.05), then B = 8 / W = 4 and the K-split at 16 lanes.  Verdict: gd1_readout.py (chain rpu 8 <= 350 us pass / > 403 stop; c_QSA <= 0.10 ms per extra row pass / > 0.15 stop).
set -u
P=/home/ttuser/ssinghal/qwen4_program; W=/home/ttuser/ssinghal/wt/qwen4_wide_d
T=$W/models/demos/blackhole/qwen4_35b_a3b/tests/perf/qsa; PY=/home/ttuser/ssinghal/main/tt-metal/python_env/bin/python; O=$P/kd/gd1
mkdir -p $O; cd $P
run() { # tag timeout users rpu extra-args...   (fused + idxtail: the shipped chain; QWEN4_QSA_ROWS8 lifts the cap, K2 index program implied)
  local tag=$1 to=$2 users=$3 rpu=$4; shift 4
  timeout -s TERM $to bin/chips.sh run kd-gd1 -- env PYTHONPATH=$W QWEN4_QSA_ROWS8=1 $PY $T/bench_mtp.py --out $O/$tag.jsonl --tag $tag --pos 8190 --fused 1 --idxtail 1 \
    --users $users --rpu $rpu "$@" > $O/$tag.log 2>&1
  local rc=$?; echo "$(date -u +%T) $tag rc=$rc"; grep '"event": "layer"' $O/$tag.jsonl | tail -1 | cut -c1-200
  [ $rc -eq 0 ] || { echo "STOP: $tag rc=$rc"; exit $rc; }
}
# stage 0, correctness gate (K-D F2): a W = 8 round always completes 2 blocks (b, b + 1); the two cores write their compressed rows into adjacent 32 B chunks of ONE cache tile, in the same 64 B
# DRAM line when b is EVEN (K0 / K1 serialised these; ttsim cannot show a DRAM write race).  K2 vs the sequential single-row programs, bit for bit, 100 launches per case on fresh buffers;
# a mismatch STOPS the window (then serialise the two writers behind RING_POS before any timing).
timeout -s TERM 900 bin/chips.sh run kd-gd1 -- env PYTHONPATH=$W $PY $T/sim_k2_rungs.py --cases u2r8_e0,u2r8_e2,u4r4_e1,u3r5_e0,u2r6_e3,u1r8_e1,u2r8_p0 --repeat 100 > $O/evenb.log 2>&1
rc=$?; echo "$(date -u +%T) evenb rc=$rc"; grep -E "^SUMMARY|^RESULT" $O/evenb.log | cut -c1-260
[ $rc -eq 0 ] || { echo "STOP: even-block write check rc=$rc (a bit mismatch = the K-D F2 race: serialise, do not time)"; exit $rc; }
K2="--x ring_pos=1"
run k2_r8 300 2 8 $K2 --prefix 1          # the headline: 16 lanes of one pair, ONE index program, per-step table
run k2_r2 240 2 2 $K2 --prefix 1          # base of the marginal (same index program, 4 lanes)
run k0_r2 240 2 2 --x ring_pos=0 --prefix 0  # E2 reference: two K0 index programs (expect 241.05)
run k2_r4 240 2 4 $K2 --prefix 0
run k2_r5 240 2 5 $K2 --prefix 0
run k2_r6 240 2 6 $K2 --prefix 0
run k2_r4_u4 240 4 4 $K2 --prefix 0       # B = 8 / W = 4 at 16 lanes per pair
# (no K0 cell at rpu 4: every rpu > 2 now REQUIRES the K2 index program (F1), the shared 4-slot ring cannot be built there; the K0 16-lane time is the E2 anchor 268.46 us)
QWEN4_QSA_KSPLIT_K=4 run ks4_r8 300 2 8 --x ring_pos=1,ksplit=1 --prefix 0   # sparse_sdpa K-split at 16 lanes (unmeasured): K = 4 -> 64 virtual rows
$PY $T/gd1_readout.py $O/*.jsonl | tee $O/verdict.txt
