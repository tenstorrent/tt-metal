#!/bin/bash
# t789: submodules + Release build of worktrees/t789 (ltx-rt tip f5a3c0431f34 plus the low-res first steps),
# as t764/build764.sh did. The C++ is that of worktrees/t764, so ccache serves nearly all of it.
# Launch: ttp detach build789 --cores 32 -- bash /home/smarton/fasth3/tt-metal/tt-project/t789/build789.sh
set -eo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t789
M=$D/build789.done; rm -f "$M"
trap 'rc=$?; echo $rc > "$M"; echo "[build789] $(date "+%F %T %Z") exit $rc"' EXIT
step() { echo "[build789] $(date '+%F %T %Z') $*"; }
U=/home/smarton/fasth3/tt-metal/.git/modules/tt_metal/third_party
export CCACHE_BASEDIR=$P/worktrees
cd $P/worktrees/t789
step "submodules"
ionice -c3 git -c protocol.file.allow=always -c submodule.tt_metal/third_party/tracy.url=$U/tracy \
  -c submodule.tt_metal/third_party/umd.url=$U/umd \
  -c submodule.tt_metal/third_party/tt-cluster-descriptors.url=$U/tt-cluster-descriptors \
  submodule update --init --recursive --jobs 3 \
  || { step "local submodule clones lack a commit: fetching from their own remotes"; ionice -c3 git submodule update --init --recursive --jobs 3; }
step "build"
ionice -c3 ./build_metal.sh --enable-ccache
step "build rc 0"
