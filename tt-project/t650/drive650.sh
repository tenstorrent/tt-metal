#!/bin/bash
# #650 driver: submodules + Release build of a tree (DRIVE_TREE, a worktree name), then the blx04 chain for CHAIN_CELLS.
# Launch: ttp detach drive650 --cores 32 -- env DRIVE_TREE=t650-3528 CHAIN_CELLS="e25s:t650-3528" bash .../t650/drive650.sh
# Relaunch unchanged after a reboot: the build is incremental and the chain adopts its jobs.
set -eo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; W=$P/worktrees/${DRIVE_TREE:?tree}; D=$P/t650
M=$D/drive650${CHAIN_ROUND:+.$CHAIN_ROUND}.done; rm -f "$M"
trap 'rc=$?; echo $rc > "$M"; echo "[drive650] $(date "+%F %T %Z") exit $rc"' EXIT
step() { echo "[drive650] $(date '+%F %T %Z') $*"; }
cd $W
if [ "${SKIP_BUILD:-0}" != 1 ]; then
  step "submodules"
  U=/home/smarton/fasth3/tt-metal/.git/modules/tt_metal/third_party
  ionice -c3 git -c protocol.file.allow=always -c submodule.tt_metal/third_party/tracy.url=$U/tracy \
    -c submodule.tt_metal/third_party/umd.url=$U/umd \
    -c submodule.tt_metal/third_party/tt-cluster-descriptors.url=$U/tt-cluster-descriptors \
    submodule update --init --recursive --jobs 3
  step "build"
  ionice -c3 ./build_metal.sh --enable-ccache
  step "build rc 0"
fi
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export TT_METAL_HOME=$W PYTHONPATH=$W:$W/ttnn:$W/tools LD_LIBRARY_PATH=$W/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
step "collect device test ids (no device opened)"
python -m pytest -c $W/pytest.ini --rootdir=$W -q --collect-only -p no:cacheprovider --tt-arch blackhole \
  "models/tt_dit/tests/models/ltx/test_pipeline_ltx_distilled.py::test_pipeline_distilled[blackhole-bh_4x8sub2x4sp1tp0-True]" \
  "models/tt_dit/tests/models/ltx/test_pipeline_ltx_distilled.py::test_pipeline_distilled[blackhole-bh_4x8sp1tp0_ring-True]"
deactivate || true
step "device chain at $(git -C $W rev-parse HEAD): $CHAIN_CELLS"
bash $D/chain650.sh
c=$(cat $D/chain650${CHAIN_ROUND:+.$CHAIN_ROUND}.done); step "chain rc $c"
exit "$c"
