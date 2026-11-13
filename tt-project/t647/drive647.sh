#!/bin/bash
# #647 driver: submodules + build of the t647 tree, CPU test collection, then the blx04 device chain.
# Launch: ttp detach drive647 --cores 32 -- bash /home/smarton/fasth3/tt-metal/tt-project/t647/drive647.sh
# Relaunch unchanged after a reboot: the build is incremental and the chain adopts its jobs.
set -eo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; W=$P/worktrees/t647; D=$P/t647
M=$D/drive647.done; rm -f "$M"
trap 'rc=$?; echo $rc > "$M"; echo "[drive647] $(date "+%F %T %Z") exit $rc"' EXIT
step() { echo "[drive647] $(date '+%F %T %Z') $*"; }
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
python -m pytest -c $W/pytest.ini --rootdir=$W -q --collect-only -p no:cacheprovider \
  models/tt_dit/tests/models/minimax_h3/test_pipeline_minimax_h3.py -k "test_traced_audio_decode_after_release and 4x8_audio_trace"
python -m pytest -c $W/pytest.ini --rootdir=$W -q --collect-only -p no:cacheprovider \
  models/tt_dit/tests/models/minimax_h3/test_pipeline_turbo_minimax_h3.py \
  -k "test_turbo_end_to_end and 4x8 and 5s and not 15s and not 4x8_line and not 4x8_WH and not 4x32"
deactivate || true
step "device chain at $(git -C $W rev-parse HEAD)"
bash $D/chain647.sh
c=$(cat $D/chain647.done); step "chain rc $c"
exit "$c"
