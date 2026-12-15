#!/bin/bash
# G-G1 chip windows (K-G, D-715; DFLASH2_PLAN K-G).  Host-only until you run it; do not edit while it runs (fixes go in g1_window_v2.sh).
#   bash g1_window.sh a   G-G1a  ONE chip, ~20 min incl. a cold JIT of the copy programs (own cache): what the 5 tap copies cost, bit-exact, stable slot address.
#                         gate: 5 copies <= 50 us (stop 100) for BOTH sources (the GDN act shard in L1, DRAM).  exit 0 PASS | 1 OVER (take the gr_read second output) | 2 STOP | 3 preflight
#   bash g1_window.sh b   G-G1b  ALL FOUR chips (task demo-e4m3), same demo as the G0 windows (B=16 users, the g0 set-A prompts, 128 new tokens), taps armed, every round's 5 x [32, 2048] read back and compared with the PREFILL taps
#                         of the same tokens (g0/taps_A/u00..u15.pt, source A): per tap PCC >= 0.999 over >= 200 rows.  exit 0 PASS | 10 run failed (no dump) | 11 gate failed | 2 preflight
#                         Time: a WARM boot is ~12 min (+ sp4 prefill of 16 x ~3.5K tokens + 128 tokens ~ 25 min in all, as the G0 pass 2).  THE FIRST BOOT OF A NEW TREE PATH IS COLD (JIT cache keyed on the kernel path: ~47 min boot, much slower prefill):
#                         set PASS_MIN=110 for it, or run the window from a tree whose path has a warm cache (the K-H integration tree once its first window ran).
# env:   TREE (default wt/qwen4_wide_g)  G0 (default $PROGRAM/g0)  ENVJ (default demo_runs/env_b16_g0_e4m3_1m.json: B=16, RESERVE_EXTRA 512)  PASS_MIN (b, default 60)  CHIP (a, default 1)  SOURCE (b: A|B, default A)
# Claims: the window takes its own claim (chips.sh acquire) and releases it; run `bin/watch_local.sh | tail -n1` first (claims=[] foreign=0, load1 <= 4).
MODE=${1:?usage: g1_window.sh a|b}
P=/home/ttuser/ssinghal/qwen4_program; D=$P/demo_runs; G=${G0:-$P/g0}; CH=$P/bin/chips.sh
TREE=${TREE:-/home/ttuser/ssinghal/wt/qwen4_wide_g}; T=$TREE/models/demos/blackhole/qwen4_35b_a3b/tests/perf/taps
PY=${PY:-/home/ttuser/ssinghal/main/tt-metal/python_env/bin/python}
TS=$(date -u +%m%d_%H%MZ); OUT=$G/g1; mkdir -p "$OUT"; LOG=$OUT/window_${MODE}_$TS.log
say() { echo "$(date -u +%H:%M:%SZ) $*" | tee -a "$LOG"; }
load1=$(cut -d' ' -f1 /proc/loadavg)
[ -f "$T/g1_pcc.py" ] || { say "PREFLIGHT: $T/g1_pcc.py missing (wrong TREE?)"; exit 2; }
say "G-G1$MODE: tree=$TREE ($(git -C "$TREE" rev-parse --short HEAD 2>/dev/null)) load1=$load1"
[ -z "$(git -C "$TREE" status --porcelain --untracked-files=no 2>/dev/null)" ] || say "WARN: $TREE has uncommitted changes"
case $MODE in
a)
  CHIP=${CHIP:-1}; TASK=gg1a
  $CH acquire $TASK 40 $CHIP | tee -a "$LOG"; [ "${PIPESTATUS[0]}" = 0 ] || { say "no claim"; exit 3; }
  timeout -s TERM 1500 $CH run $TASK -- bash -c ". $P/b5/b5-model/p0/p0_tree_env_v1.sh $TREE /home/ttuser/ssinghal/wt/qwen4_merged_build && cd $TREE && TT_METAL_OPERATION_TIMEOUT_SECONDS=60 taskset -c 0-3 $PY $T/g1a_copy_bench.py" 2>&1 | grep -v -E "UMD|info +\|" | tee -a "$LOG"
  rc=${PIPESTATUS[0]}; $CH release $TASK | tee -a "$LOG"
  say "G-G1a rc=$rc (0 PASS, 1 OVER, 2 STOP)"; exit $rc;;
b)
  SRC=${SOURCE:-A}; PASS_MIN=${PASS_MIN:-60}; ENVJ=${ENVJ:-$D/env_b16_g0_e4m3_1m.json}
  [ -f "$G/taps_A/CAPTURE_OK.json" ] || { say "PREFLIGHT: $G/taps_A/CAPTURE_OK.json missing (set A prefill taps)"; exit 2; }
  [ -f "$G/prompts_A.json" ] && [ -f "$G/tok_gen_A.json" ] || { say "PREFLIGHT: g0 prompts_A.json / tok_gen_A.json missing"; exit 2; }
  DUMP=$OUT/taps_dump_$TS.pt
  $CH acquire demo-e4m3 $((PASS_MIN + 40)) 0 1 2 3 | tee -a "$LOG"; [ "${PIPESTATUS[0]}" = 0 ] || { say "no claim"; exit 2; }
  say "decode run start (time box ${PASS_MIN} min, SIGTERM) -> $DUMP"
  QWEN4_DFL_TAP_SOURCE=$SRC TREE=$TREE timeout -s TERM ${PASS_MIN}m $CH run demo-e4m3 -- bash $T/g1_run_decode.sh 16 "$ENVJ" "$G/prompts_A.json" 3600 "$DUMP" > $OUT/decode_$TS.log 2>&1
  rc=$?; $CH release demo-e4m3 | tee -a "$LOG"
  say "decode rc=$rc log=$OUT/decode_$TS.log boot: $(grep -m1 'built .* layers' $OUT/decode_$TS.log | cut -c1-110)"
  [ -f "$DUMP" ] || { say "FAILED: no dump"; exit 10; }
  (cd $TREE && PYTHONPATH=$TREE nice -n 19 taskset -c 4-7 $PY $T/g1_pcc.py compare --prefill $G/taps_A --dump "$DUMP" --source $SRC --json $OUT/g1_pcc_$TS.json) 2>&1 | tee -a "$LOG"
  [ "${PIPESTATUS[0]}" = 0 ] && { say "G-G1b PASS"; exit 0; }
  say "G-G1b gate FAILED (see $OUT/g1_pcc_$TS.json: skipped counts tell stream divergence from a tap error)"; exit 11;;
*) echo "mode must be a or b"; exit 2;;
esac
