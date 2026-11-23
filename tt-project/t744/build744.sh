#!/bin/bash
# t744: submodules + Release build of the landing head (worktrees/t744, detached), as t702/build702.sh did.
# Launch: ttp detach build744 --cores 32 -- bash /home/smarton/fasth3/tt-metal/tt-project/t744/build744.sh
set -eo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; W=$P/worktrees/t744; D=$P/t744
M=$D/build744.done; rm -f "$M"
trap 'rc=$?; echo $rc > "$M"; echo "[build744] $(date "+%F %T %Z") exit $rc"' EXIT
step() { echo "[build744] $(date '+%F %T %Z') $*"; }
cd $W
step "submodules"
U=/home/smarton/fasth3/tt-metal/.git/modules/tt_metal/third_party
ionice -c3 git -c protocol.file.allow=always -c submodule.tt_metal/third_party/tracy.url=$U/tracy \
  -c submodule.tt_metal/third_party/umd.url=$U/umd \
  -c submodule.tt_metal/third_party/tt-cluster-descriptors.url=$U/tt-cluster-descriptors \
  submodule update --init --recursive --jobs 3 \
  || { step "local submodule clones lack a commit: fetching from their own remotes"; ionice -c3 git submodule update --init --recursive --jobs 3; }
step "build"
export CCACHE_BASEDIR=$P/worktrees
ionice -c3 ./build_metal.sh --enable-ccache
step "build rc 0"
git rev-parse HEAD > $D/COMMIT
