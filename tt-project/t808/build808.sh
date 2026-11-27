#!/bin/bash
# t808: submodules + Release build of worktrees/t808 (ltx-rt tip f5a3c0431f34 plus #789's low-res first steps),
# as t789/build789.sh did. The C++ is that of worktrees/t789, so ccache serves nearly all of it.
# Launch: ttp detach build808 --cores 16 -- bash /home/smarton/fasth3/tt-metal/tt-project/t808/build808.sh
set -eo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t808
M=$D/build808.done; rm -f "$M"
trap 'rc=$?; echo $rc > "$M"; echo "[build808] $(date "+%F %T %Z") exit $rc"' EXIT
step() { echo "[build808] $(date '+%F %T %Z') $*"; }
U=/home/smarton/fasth3/tt-metal/.git/modules/tt_metal/third_party
export CCACHE_BASEDIR=$P/worktrees
cd $P/worktrees/t808
step "submodules"
ionice -c3 git -c protocol.file.allow=always -c submodule.tt_metal/third_party/tracy.url=$U/tracy \
  -c submodule.tt_metal/third_party/umd.url=$U/umd \
  -c submodule.tt_metal/third_party/tt-cluster-descriptors.url=$U/tt-cluster-descriptors \
  submodule update --init --recursive --jobs 3 \
  || { step "local submodule clones lack a commit: fetching from their own remotes"; ionice -c3 git submodule update --init --recursive --jobs 3; }
step "build"
ionice -c3 ./build_metal.sh --enable-ccache
git rev-parse HEAD > $D/COMMIT.t808
step "build rc 0"
