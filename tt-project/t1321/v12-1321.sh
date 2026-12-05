#!/bin/bash
# v12-1321.sh: the adapter v1.2 arm of task #1321 (label lxh12), on blx04's broker, then its CPU rows and pages.
#   1. chain v12c, one job: the driver converts base H3 + adapter v1.2 on the device and writes our own leaf (about 63 G
#      under /home/smarton/fasth3/data/t1321/dit_cache). Whether that fits one 600 s job is not known beforehand: a job
#      the clock cut leaves no leaf, and no second blind try is made (exit 21; the job is then restructured, never longer).
#   2. chain v12, at most two jobs: seeds 44, 42, 43 from the leaf, one load, as job 733 did for v1.3.
#   3. after1321.sh: exports, rows, tables, decisions, pages.
# Exit 0 all three done; 21 no leaf after the convert job; 22 the render chain failed; else after1321.sh's exit.
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1321; P=/home/smarton/fasth3/tt-metal
PLAN=ex4s-n243-f4-a-s44,ex4s-n243-f4-a-s42,ex4s-n243-f4-a-s43
L=$R/dit_cache/minimax-h3/transformer_resident_adaln_minimax_h3_fl2v_turbo_4step_v1.2_768p_bf16_c3d4a2cf618e_x1.0/TP4_0_SP8_1_mesh4x8_bf16
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
cd $P
if [ ! -e $L/cache_dict.json ]; then
  # the base checkpoint and the adapter into the page cache while the job waits in line (read only)
  tt-project/harness/bin/fasth3-cpu bash -c 'cat /home/smarton/models/minimax-h3/transformer/*.safetensors /home/smarton/models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_v1.2_768p_bf16.safetensors > /dev/null' &
  warm=$!
  rc=0; EXPECT_G=63 bash $D/chain1321.sh v12c lxh12 $PLAN - 1 || rc=$?
  wait $warm 2>/dev/null || true
  echo "V12 convert chain ended rc=$rc at $(now); leaf $([ -e $L/cache_dict.json ] && echo published || echo missing)"
  ls -la $(dirname $L) 2>/dev/null | cut -c1-160
fi
[ -e $L/cache_dict.json ] || { echo "V12 no leaf after the convert job $(now)"; exit 21; }
if [ ! -e $R/out/lxh12/done ]; then
  rc=0; EXPECT_G=1.2 bash $D/chain1321.sh v12 lxh12 $PLAN - 2 || rc=$?
  echo "V12 render chain ended rc=$rc at $(now)"
fi
[ -e $R/out/lxh12/done ] || { echo "V12 the render chain kept only: $(ls $R/out/lxh12/*.json 2>/dev/null | wc -l) clips $(now)"; exit 22; }
echo 0 > $D/v12.all; bash $D/after1321.sh $D/v12.all
