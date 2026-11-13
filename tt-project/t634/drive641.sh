#!/bin/bash
# #641 driver: build the t641 tree, run the CPU tests, then the blx04 device chain (unit, LTX-2.3/2.5 e2e on and off).
# Launch: ttp detach drive641 --cores 8 -- bash /home/smarton/fasth3/tt-metal/tt-project/t634/drive641.sh
# Relaunch unchanged after a reboot: the build is incremental and the chain adopts its jobs.
set -eo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; W=$P/worktrees/t641; R=/home/smarton/fasth3/data/t634; D=$P/t634
M=$D/drive641.done; rm -f "$M"
trap 'rc=$?; echo $rc > "$M"; echo "[drive641] $(date "+%F %T %Z") exit $rc"' EXIT
step() { echo "[drive641] $(date '+%F %T %Z') $*"; }
cd $W
step "submodules"
ionice -c3 git -c submodule.tt_metal/third_party/tracy.url=https://github.com/tenstorrent-metal/tracy.git \
  -c submodule.tt_metal/third_party/umd.url=https://github.com/tenstorrent/tt-umd.git \
  -c submodule.tt_metal/third_party/tt-cluster-descriptors.url=https://github.com/tenstorrent/tt-cluster-descriptors.git \
  submodule update --init --recursive --jobs 8
step "build"
ionice -c3 ./build_metal.sh
step "build rc 0"
step "cpu tests"
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export TT_METAL_HOME=$W PYTHONPATH=$W:$W/ttnn:$W/tools LD_LIBRARY_PATH=$W/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
python -m pytest --rootdir=. --confcutdir=. -q -p no:cacheprovider \
  models/tt_dit/tests/models/ltx/test_conv3d_sweep_halo_cpu.py \
  models/tt_dit/tests/models/ltx/test_unpatch_yuv_layout.py \
  models/tt_dit/tests/unit/test_yuv_d2h_timing.py \
  models/tt_dit/tests/unit/test_yuv_d2h_patch_input.py \
  models/tt_dit/tests/unit/test_vae_ltx_fold_d2s.py \
  models/tt_dit/tests/unit/test_vae_ltx_fuse_residual.py
bash $P/harness/checks/ltx-unit-tests.sh
bash $P/harness/checks/ltx-ref-tests.sh
step "cpu tests rc 0"
deactivate || true
# keep #634's round-3 outputs (old base) before the chain overwrites out_<mode>
for m in unit e23on e23off e25on e25off; do [ -d $R/out_$m ] && [ ! -d $R/r3_out_$m ] && mv $R/out_$m $R/r3_out_$m; done
git -C $W rev-parse HEAD > $R/T634_COMMIT
step "device chain at $(cat $R/T634_COMMIT)"
env CHAIN_ROUND=r4 CHAIN_MODES="unit e23on e23off e25on e25off" bash $D/chain634.sh
c=$(cat $D/chain634.done); step "chain rc $c"
exit "$c"
