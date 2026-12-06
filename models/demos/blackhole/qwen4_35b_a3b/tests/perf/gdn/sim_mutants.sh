#!/bin/bash
# D-92 / skill tt-tiny-op-fusion: deliberately-broken gdn_step2 kernels on the ttsim ladder, to show the sim detects the bug classes of a CB-protocol program.
#   bash sim_mutants.sh control|m1_drop_push|m2_wrong_pages|m3_wrong_stage_page|m4_extra_wait   (one sim job; sim.sh only)
# The mutant is a sed-edited COPY of fused/{gdn_step2/kernels,kernels} in a scratch tree (QWEN4_GDN2_KERNEL_DIR); the audited sources are never touched.
set -u
W=/home/ttuser/ssinghal/wt/qwen4_gdn; F=$W/models/demos/blackhole/qwen4_35b_a3b/ttnn/fused; S=${SCRATCH:-/tmp/claude-1000/s/813271659990/scratchpad}/gdn2_mut_$1
D=/home/ttuser/ssinghal/qwen4_program/b2/b2-gdn/sim/step2
rm -rf "$S"; mkdir -p "$S/ttnn/fused"; cp -r "$F/gdn_step2/kernels" "$S/ttnn/fused/gdn_step2_kernels_tmp"; mkdir -p "$S/ttnn/fused/gdn_step2"; mv "$S/ttnn/fused/gdn_step2_kernels_tmp" "$S/ttnn/fused/gdn_step2/kernels"; cp -r "$F/kernels" "$S/ttnn/fused/kernels"
K=$S/ttnn/fused/gdn_step2/kernels
case $1 in
  control) ;;
  m1_drop_push)       sed -i '0,/CircularBuffer(cb_p2).push_back(qkv_tiles);/s///' $K/reader.cpp;;                    # row B's projection tiles are never handed over: the compute waits forever
  m2_wrong_pages)     sed -i '0,/CircularBuffer(cb_s).push_back(3);/s//CircularBuffer(cb_s).push_back(2);/' $K/reader.cpp;; # one slot page short per tile: a count mismatch, the consumer waits for the missing page
  m3_wrong_stage_page) perl -0pi -e 's/(\{\.page_id = ring_base \+ qkv_pages\[t\]\}\);.*?)\{\.page_id = ring_base \+ qkv_pages\[t\]\}\);/$1\{.page_id = ring_base + qkv_pages[t] + 1\});/s' $K/reader.cpp;; # a wrong page id (stage B, the second such write): data, no hang
  m4_extra_wait)      sed -i '0,/CircularBuffer(cb_p2).push_back(qkv_tiles);/s//CircularBuffer(cb_p2).push_back(qkv_tiles); CircularBuffer(cb_p2).wait_front(qkv_tiles + 1);/' $K/reader.cpp;; # the producer waits for a page nobody pushes
  *) echo "usage: $0 control|m1_drop_push|m2_wrong_pages|m3_wrong_stage_page|m4_extra_wait"; exit 1;;
esac
diff -u "$F/gdn_step2/kernels/reader.cpp" $K/reader.cpp | head -20
cd $W && /home/ttuser/ssinghal/qwen4_program/bin/sim.sh run gdn_step2_mut_$1 -t ${TMO:-150} -- env PYTHONPATH=$W QWEN4_GDN2_KERNEL_DIR=$K QWEN4_GDN2_UNRUN_OK=1 QWEN4_GDN2_FOOTPRINT=model TT_METAL_OPERATION_TIMEOUT_SECONDS=600 /home/ttuser/ssinghal/main/tt-metal/python_env/bin/python models/demos/blackhole/qwen4_35b_a3b/tests/perf/gdn/wp1_smoke.py --label sim_mut_$1 --rows 4 --steps 1 --stage-dram b > $D/mut_$1.log 2>&1
rc=$?
echo "MUTANT $1: rc=$rc ($(grep -c '"passed": true' $D/mut_$1.log) passed lines, $(grep -c '"passed": false' $D/mut_$1.log) failed lines; rc 124 = sim timeout = hang)"
grep -E '^\{"ev": "(step|done|bad_items_s2)"' $D/mut_$1.log | cut -c1-260 | head -4
