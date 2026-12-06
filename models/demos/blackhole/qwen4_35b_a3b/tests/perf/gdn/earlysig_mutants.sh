#!/bin/bash
# D-92: deliberately-broken L-C (QWEN4_GDN_EARLY_SIG=N, sigmoid(z) of the first N z tiles at kernel start) on the ttsim ladder: every mutant must FAIL (bit gate against the STOCK digests) or HANG
# (rc 124 = sim timeout), the control must pass.   bash earlysig_mutants.sh control|e1_drop_push|e2_wait_one_more|e3_tail_index_off|e4_early_wrong_tile|e5_late_index_off|e6_no_z_push|e7_no_z_barrier|e8_pop_z_early|h1_host_cb_index|h2_no_unpack_to_dest
# e* are sed/perl-edited COPIES of fused/{gdn_step/kernels,kernels} in a scratch tree (QWEN4_GDN_KERNEL_DIR); h* patch the HOST in the process.  A mutation that did not change the file aborts (rc 9).
# env: N (default 2), ROWS (default 4), TMO (sim timeout, default 200 s).
set -u
W=/home/ttuser/ssinghal/wt/qwen4_gdn; F=$W/models/demos/blackhole/qwen4_35b_a3b/ttnn/fused; S=${SCRATCH:-/tmp/claude-1000/s/813271659990/scratchpad}/earlysig_mut_$1
D=/home/ttuser/ssinghal/qwen4_program/b2/b2-gdn/sim/earlysig; SD=/home/ttuser/ssinghal/qwen4_program/b2/b2-gdn/sim/snapout; N=${N:-2}; ROWS=${ROWS:-4}
PY=/home/ttuser/ssinghal/main/tt-metal/python_env/bin/python; T=models/demos/blackhole/qwen4_35b_a3b/tests/perf/gdn/snapout_smoke.py
mkdir -p $D; rm -rf "$S"; mkdir -p "$S/ttnn/fused/gdn_step"; cp -r "$F/gdn_step/kernels" "$S/ttnn/fused/gdn_step/kernels"; cp -r "$F/kernels" "$S/ttnn/fused/kernels"
K=$S/ttnn/fused/gdn_step/kernels
case $1 in
  control|h1_host_cb_index|h2_no_unpack_to_dest) ;;
  e1_drop_push)        sed -i '/CircularBuffer(cb_sige).push_back(early_sig);/d' $K/compute.cpp;;                                            # the tail never gets the early sigmoid: HANG
  e2_wait_one_more)    sed -i 's|CircularBuffer(cb_sige).wait_front(early_sig);|CircularBuffer(cb_sige).wait_front(early_sig + 1);|' $K/compute.cpp;; # one page more than pushed: HANG
  e3_tail_index_off)   sed -i 's|copy_tile(sig_cb, j < early_sig ? j : j - early_sig, 1);|copy_tile(sig_cb, j < early_sig ? 0 : j - early_sig, 1);|' $K/compute.cpp;; # the tail reads early tile 0 for every early tile
  e4_early_wrong_tile) sed -i 's|copy_tile(cb_z, j, j);|copy_tile(cb_z, (j + 1) % head_tiles, j);|' $K/compute.cpp;;                              # the early sigmoid of the wrong z tile
  e5_late_index_off)   sed -i 's|copy_tile(cb_z, early_sig + j, j);|copy_tile(cb_z, j, j);|' $K/compute.cpp;;                                    # the tail recomputes z tiles 0.. instead of early_sig..
  e6_no_z_push)        perl -0pi -e 's/(\{\.trid = z_trid\}\);[^\n]*\n\s*)CircularBuffer\(cb_z\)\.push_back\(head_tiles\);/$1/' $K/reader.cpp;; # z never pushed: the early sigmoid waits forever: HANG
  e7_no_z_barrier)     sed -i '/noc.async_read_barrier<NocOptions::TXN_ID>({.trid = z_trid});/d' $K/reader.cpp;;                              # z pushed before it landed (a NoC race: may be NOT detectable on the sim)
  e8_pop_z_early)      sed -i '/CircularBuffer(cb_sige).push_back(early_sig);/a\    CircularBuffer(cb_z).pop_front(head_tiles);' $K/compute.cpp;;                                        # the tail's wait on z never completes: HANG
  *) echo "usage: see the header"; exit 1;;
esac
for f in reader compute; do diff -u "$F/gdn_step/kernels/$f.cpp" $K/$f.cpp | grep -E '^[-+][^-+]' | head -4; done
case $1 in control|h*) ;; *) if diff -rq "$F/gdn_step/kernels" $K > /dev/null; then echo "MUTANT $1: the edit did not apply"; exit 9; fi;; esac
PRE=""
[ "$1" = h1_host_cb_index ] && PRE="gs.CB_SIGE = 35"
[ "$1" = h2_no_unpack_to_dest ] && PRE="o = fp.compute_kernel; fp.compute_kernel = lambda *a, **k: o(*a, **{**k, 'unpack_to_dest_fp32': tuple(x for x in k['unpack_to_dest_fp32'] if x != gs.CB_SIGE)})"
cd $W && /home/ttuser/ssinghal/qwen4_program/bin/sim.sh run earlysig_mut_$1 -t ${TMO:-200} -- env PYTHONPATH=$W QWEN4_GDN_KERNEL_DIR=$K QWEN4_GDN_P3=1 QWEN4_GDN_PRESET=p3 QWEN4_GDN_DEPTH_OUT=2 QWEN4_GDN_EARLY_SIG=$N TT_METAL_OPERATION_TIMEOUT_SECONDS=600 \
  $PY -c "
import runpy, sys
sys.argv = ['$T', '--label', 'sim_earlysig_mut_$1', '--rows', '$ROWS', '--steps', '1', '--digests', '$SD/digests_r${ROWS}_p3.json']
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import gdn_step as gs, program as fp
$PRE
runpy.run_path('$T', run_name='__main__')
" > $D/mut_$1.log 2>&1
rc=$?
echo "MUTANT $1 (N=$N rows=$ROWS): rc=$rc ($(grep -c '"passed": true' $D/mut_$1.log) passed lines, $(grep -c '"passed": false' $D/mut_$1.log) failed lines; rc 124 = sim timeout = hang; rc 3 = detected)"
grep -E '^\{"ev": "(step|done)"' $D/mut_$1.log | cut -c1-420 | head -2
