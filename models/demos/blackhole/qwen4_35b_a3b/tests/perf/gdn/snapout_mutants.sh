#!/bin/bash
# D-92: deliberately-broken L-A (QWEN4_GDN_SNAPOUT, gdn_step recurrent_out) on the ttsim ladder: every mutant must FAIL the bit gate of snapout_smoke.py, the control must pass.
#   bash snapout_mutants.sh control|a1_write_in_place|a2_drop_tail_chunk|a3_reader_base_is_state|h1_read_state|h2_write_third_tensor   (one sim job; sim.sh only)
# a* are sed/perl-edited COPIES of fused/{gdn_step/kernels,kernels} in a scratch tree (QWEN4_GDN_KERNEL_DIR); h* break the HOST call sequence (snapout_smoke.py --mutant).
# The default (p3 preset) writes 12 state tiles from the writer (NoC 0) and the last 4 from the reader (NoC 1): a1 hits the first, a2 / a3 the second.
set -u
W=/home/ttuser/ssinghal/wt/qwen4_gdn; F=$W/models/demos/blackhole/qwen4_35b_a3b/ttnn/fused; S=${SCRATCH:-/tmp/claude-1000/s/813271659990/scratchpad}/snapout_mut_$1
D=/home/ttuser/ssinghal/qwen4_program/b2/b2-gdn/sim/snapout
rm -rf "$S"; mkdir -p "$S/ttnn/fused/gdn_step"; cp -r "$F/gdn_step/kernels" "$S/ttnn/fused/gdn_step/kernels"; cp -r "$F/kernels" "$S/ttnn/fused/kernels"
K=$S/ttnn/fused/gdn_step/kernels; MUT=""
case $1 in
  control) ;;
  a1_write_in_place)       perl -0pi -e 's/(CircularBuffer\(cb_outs\),\s*)state_w(,\s*state_chunk)/$1state$2/' $K/writer.cpp;;                                  # the writer's chunk writes go over the state it read: state != S0 after call 1, snap misses 12 tiles
  a2_drop_tail_chunk)      sed -i 's|skip_state_write ? 0 : split_tiles \* fp32_tile_bytes / state_chunk|skip_state_write ? 0 : split_tiles * fp32_tile_bytes / state_chunk - 1|' $K/reader.cpp;; # the reader's NoC-1 tail writes one chunk short: one snap tile keeps its NaN
  a3_reader_base_is_state) sed -i 's|TensorAccessor(state_args, state_out_addr);  // same layout, other base: the writes only|TensorAccessor(state_args, state_addr);|' $K/reader.cpp;;      # the reader's write accessor uses the READ base: its tail goes in place
  h1_read_state|h2_write_third_tensor) ;;
  *) echo "usage: $0 control|a1_write_in_place|a2_drop_tail_chunk|a3_reader_base_is_state|h1_read_state|h2_write_third_tensor"; exit 1;;
esac
for f in reader writer; do diff -u "$F/gdn_step/kernels/$f.cpp" $K/$f.cpp | grep -E '^[-+][^-+]' | head -4; done
case $1 in control|h*) ;; *) if diff -rq "$F/gdn_step/kernels" $K > /dev/null; then echo "MUTANT $1: the edit did not apply"; exit 9; fi;; esac
MUTFLAG=""; [ "$1" = h1_read_state ] && MUTFLAG="--mutant read_state"; [ "$1" = h2_write_third_tensor ] && MUTFLAG="--mutant write_snap"
cd $W && /home/ttuser/ssinghal/qwen4_program/bin/sim.sh run snapout_mut_$1 -t ${TMO:-300} -- env PYTHONPATH=$W QWEN4_GDN_KERNEL_DIR=$K TT_METAL_OPERATION_TIMEOUT_SECONDS=600 /home/ttuser/ssinghal/main/tt-metal/python_env/bin/python models/demos/blackhole/qwen4_35b_a3b/tests/perf/gdn/snapout_smoke.py --label sim_snapout_mut_$1 --rows 4 --steps 1 $MUTFLAG > $D/mut_$1.log 2>&1
rc=$?
echo "MUTANT $1: rc=$rc ($(grep -c '"passed": true' $D/mut_$1.log) passed lines, $(grep -c '"passed": false' $D/mut_$1.log) failed lines; rc 124 = sim timeout = hang; rc 3 = detected)"
grep -E '^\{"ev": "(step|done)"' $D/mut_$1.log | cut -c1-420 | head -3
