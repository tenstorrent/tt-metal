#!/bin/bash
# #697: submodules + Release build (Tracy on by default in build_metal.sh at e0812fb0b0d) of the t697 tree, sulphur's serving commit.
# Launch: ttp detach build697 --cores 32 -- bash /home/smarton/fasth3/tt-metal/tt-project/t697/build697.sh
set -eo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; W=$P/worktrees/t697; D=$P/t697
M=$D/build697.done; rm -f "$M"
trap 'rc=$?; echo $rc > "$M"; echo "[build697] $(date "+%F %T %Z") exit $rc"' EXIT
step() { echo "[build697] $(date '+%F %T %Z') $*"; }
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
git rev-parse HEAD > $D/COMMIT
