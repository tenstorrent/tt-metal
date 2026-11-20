#!/bin/bash
# #701: submodules + Release build of the t701 tree (ltx-rt tip + the preamble cache), as #697 built its tree.
# Launch: ttp detach build701 --cores 32 -- bash /home/smarton/fasth3/tt-metal/tt-project/t701/build701.sh
set -eo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; W=$P/worktrees/t701; D=$P/t701
M=$D/build701.done; rm -f "$M"
trap 'rc=$?; echo $rc > "$M"; echo "[build701] $(date "+%F %T %Z") exit $rc"' EXIT
step() { echo "[build701] $(date '+%F %T %Z') $*"; }
cd $W
step "submodules"
U=/home/smarton/fasth3/tt-metal/.git/modules/tt_metal/third_party
ionice -c3 git -c protocol.file.allow=always -c submodule.tt_metal/third_party/tracy.url=$U/tracy \
  -c submodule.tt_metal/third_party/umd.url=$U/umd \
  -c submodule.tt_metal/third_party/tt-cluster-descriptors.url=$U/tt-cluster-descriptors \
  submodule update --init --recursive --jobs 3
step "build"
export CCACHE_BASEDIR=$P/worktrees
ionice -c3 ./build_metal.sh --enable-ccache
step "build rc 0"
step "tracy flag: $(grep -E '^ENABLE_TRACY' build_Release/CMakeCache.txt)"
git rev-parse HEAD > $D/BUILD_COMMIT
