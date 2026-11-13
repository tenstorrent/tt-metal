#!/bin/bash
# #645 driver: submodules + build of the t645 tree, CPU test collection, then the blx04 device chain.
# Launch: ttp detach drive645 --cores 32 -- bash /home/smarton/fasth3/tt-metal/tt-project/t645/drive645.sh
# Relaunch unchanged after a reboot: the build is incremental and the chain adopts its jobs.
set -eo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; W=$P/worktrees/t645; D=$P/t645
M=$D/drive645.done; rm -f "$M"
trap 'rc=$?; echo $rc > "$M"; echo "[drive645] $(date "+%F %T %Z") exit $rc"' EXIT
step() { echo "[drive645] $(date '+%F %T %Z') $*"; }
cd $W
step "submodules"
# Clone the submodules from the root checkout's module repos (local, fast); GitHub's umd clone stalled (run 2514).
U=/home/smarton/fasth3/tt-metal/.git/modules/tt_metal/third_party
ionice -c3 git -c protocol.file.allow=always -c submodule.tt_metal/third_party/tracy.url=$U/tracy \
  -c submodule.tt_metal/third_party/umd.url=$U/umd \
  -c submodule.tt_metal/third_party/tt-cluster-descriptors.url=$U/tt-cluster-descriptors \
  submodule update --init --recursive --jobs 3
step "build"
ionice -c3 ./build_metal.sh --enable-ccache
step "build rc 0"
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export TT_METAL_HOME=$W PYTHONPATH=$W:$W/ttnn:$W/tools LD_LIBRARY_PATH=$W/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
step "collect device test ids (no device opened)"
python -m pytest -c $W/pytest.ini --rootdir=$W -q --collect-only -p no:cacheprovider --tt-arch blackhole \
  "models/tt_dit/tests/models/ltx/test_pipeline_ltx_distilled.py::test_pipeline_distilled[blackhole-bh_4x8sub2x4sp1tp0-True]" \
  "models/tt_dit/tests/models/ltx/test_pipeline_ltx_distilled.py::test_pipeline_distilled[blackhole-bh_4x8sp1tp0_ring-True]" \
  models/tt_dit/tests/unit/test_conv3d_residual.py
deactivate || true
step "device chain at $(git -C $W rev-parse HEAD)"
bash $D/chain645.sh
c=$(cat $D/chain645.done); step "chain rc $c"
exit "$c"
