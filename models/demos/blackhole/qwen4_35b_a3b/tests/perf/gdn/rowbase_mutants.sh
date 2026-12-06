#!/bin/bash
# D-92: deliberately-broken L-B (QWEN4_GDN_ROWBASE, in_row_base / out_row_base) on the ttsim ladder: every mutant must FAIL the bit gate of rowbase_smoke.py, the control must pass.
#   bash rowbase_mutants.sh control|b1_no_conv_shift|b2_writer_cores_own_lanes|b3_z_source_unshifted|b4_ab_source_unshifted|b5_out_base_ignored|b6_out_source_row_shifted|b7_shift_off_by_one|h1_no_in_base|h2_no_out_base
# b* are sed/perl-edited COPIES of fused/{gdn_step/kernels,kernels} in a scratch tree (QWEN4_GDN_KERNEL_DIR); h* break the HOST call (rowbase_smoke.py --mutant).  A mutation that did not change the file aborts (rc 9):
# a text that drifted (clang-format) must never turn a mutant into a silent control.
set -u
W=/home/ttuser/ssinghal/wt/qwen4_gdn; F=$W/models/demos/blackhole/qwen4_35b_a3b/ttnn/fused; S=${SCRATCH:-/tmp/claude-1000/s/813271659990/scratchpad}/rowbase_mut_$1
D=/home/ttuser/ssinghal/qwen4_program/b2/b2-gdn/sim/rowbase
rm -rf "$S"; mkdir -p "$S/ttnn/fused/gdn_step"; cp -r "$F/gdn_step/kernels" "$S/ttnn/fused/gdn_step/kernels"; cp -r "$F/kernels" "$S/ttnn/fused/kernels"
K=$S/ttnn/fused/gdn_step/kernels
case $1 in
  control|h1_no_in_base|h2_no_out_base) ;;
  b1_no_conv_shift)          sed -i 's|if (in_row_base) {  // tile t landed|if (0) {  // tile t landed|' $K/reader.cpp;;                                      # call 2 convolves the x rows (a/b/z still shifted): wrong outputs
  b2_writer_cores_own_lanes) sed -i 's|writes ? 0 : get_arg_val<uint32_t>(arg_items0),|get_arg_val<uint32_t>(arg_items0),|; s|writes ? rows_ct - 1 : get_arg_val<uint32_t>(arg_items0 + 2 \* (items - 1)),|get_arg_val<uint32_t>(arg_items0 + 2 * (items - 1)),|' $K/reader.cpp;; # the cores that write the newest ring slot shift only their own lanes: w2 rows of the other lanes stay unshifted
  b3_z_source_unshifted)     sed -i 's|tile_row_offset(z_lane + in_row_base)|tile_row_offset(z_lane)|' $K/reader.cpp;;                                         # z of the x row (gated norm wrong)
  b4_ab_source_unshifted)    sed -i 's|tile_row_offset(lane + in_row_base)|tile_row_offset(lane)|' $K/reader.cpp;;                                             # a/b (decay, beta) of the x row
  b5_out_base_ignored)       sed -i 's|const uint32_t out_lane = lane + out_row_base;|const uint32_t out_lane = lane;|' $K/writer.cpp;;                       # call 2 overwrites rows 0..B-1
  b6_out_source_row_shifted) sed -i "/in the core's gated tile/ s/(lane >> 4)/(out_lane >> 4)/; /in the core's gated tile/ s/(lane & 15)/(out_lane \& 15)/" $K/writer.cpp;; # the SOURCE row in the gated tile moved too (junk row)
  b7_shift_off_by_one)       perl -0pi -e 's/(writes \? rows_ct - 1 : get_arg_val<uint32_t>\(arg_items0 \+ 2 \* \(items - 1\)\),\s*)in_row_base\)/$1in_row_base + 1)/' $K/reader.cpp;; # the conv rows come from the wrong source row
  *) echo "usage: see the header"; exit 1;;
esac
for f in reader writer; do diff -u "$F/gdn_step/kernels/$f.cpp" $K/$f.cpp | grep -E '^[-+][^-+]' | head -4; done
case $1 in control|h*) ;; *) if diff -rq "$F/gdn_step/kernels" $K > /dev/null; then echo "MUTANT $1: the edit did not apply"; exit 9; fi;; esac
MUTFLAG=""; [ "$1" = h1_no_in_base ] && MUTFLAG="--mutant no_in_base"; [ "$1" = h2_no_out_base ] && MUTFLAG="--mutant no_out_base"
cd $W && /home/ttuser/ssinghal/qwen4_program/bin/sim.sh run rowbase_mut_$1 -t ${TMO:-300} -- env PYTHONPATH=$W QWEN4_GDN_KERNEL_DIR=$K TT_METAL_OPERATION_TIMEOUT_SECONDS=600 /home/ttuser/ssinghal/main/tt-metal/python_env/bin/python models/demos/blackhole/qwen4_35b_a3b/tests/perf/gdn/rowbase_smoke.py --label sim_rowbase_mut_$1 --rows 4 --steps 1 $MUTFLAG > $D/mut_$1.log 2>&1
rc=$?
echo "MUTANT $1: rc=$rc ($(grep -c '"passed": true' $D/mut_$1.log) passed lines, $(grep -c '"passed": false' $D/mut_$1.log) failed lines; rc 124 = sim timeout = hang; rc 3 = detected)"
grep -E '^\{"ev": "(step|done)"' $D/mut_$1.log | cut -c1-520 | head -2
