#!/bin/bash
# t769: submodules + Release build of worktrees/t769 (origin/ltx-rt + this task's Python-only AGMM pin and fidelity
# changes), as t767/build767.sh did. The C++ is ltx-rt's; Python edits need no rebuild.
# Launch: ttp detach build769 --cores 24 -- bash /home/smarton/fasth3/tt-metal/tt-project/t769/build769.sh
set -eo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t769; W=$P/worktrees/t769
M=$D/build769.done; rm -f "$M"
trap 'rc=$?; echo $rc > "$M"; echo "[build769] $(date "+%F %T %Z") exit $rc"' EXIT
step() { echo "[build769] $(date '+%F %T %Z') $*"; }
U=/home/smarton/fasth3/tt-metal/.git/modules/tt_metal/third_party
export CCACHE_BASEDIR=$P/worktrees
cd $W
step "submodules"
ionice -c3 git -c protocol.file.allow=always -c submodule.tt_metal/third_party/tracy.url=$U/tracy \
  -c submodule.tt_metal/third_party/umd.url=$U/umd \
  -c submodule.tt_metal/third_party/tt-cluster-descriptors.url=$U/tt-cluster-descriptors \
  submodule update --init --recursive --jobs 3 \
  || { step "local submodule clones lack a commit: fetching from their own remotes"; ionice -c3 git submodule update --init --recursive --jobs 3; }
step "build"
ionice -c3 ./build_metal.sh --enable-ccache
step "build rc 0"
git rev-parse HEAD > $D/COMMIT.build
