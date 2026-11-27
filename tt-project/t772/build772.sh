#!/bin/bash
# t772: submodules + Release build of worktrees/t772 (t764-sol-10eros-tip + the Sol schedule), as t764/build764.sh did.
# Launch: ttp detach build772 --cores 16 -- bash /home/smarton/fasth3/tt-metal/tt-project/t772/build772.sh
set -eo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t772
M=$D/build772.done; rm -f "$M"
trap 'rc=$?; echo $rc > "$M"; echo "[build772] $(date "+%F %T %Z") exit $rc"' EXIT
step() { echo "[build772] $(date '+%F %T %Z') $*"; }
U=/home/smarton/fasth3/tt-metal/.git/modules/tt_metal/third_party
export CCACHE_BASEDIR=$P/worktrees
cd $P/worktrees/t772
step "submodules"
ionice -c3 git -c protocol.file.allow=always -c submodule.tt_metal/third_party/tracy.url=$U/tracy \
  -c submodule.tt_metal/third_party/umd.url=$U/umd \
  -c submodule.tt_metal/third_party/tt-cluster-descriptors.url=$U/tt-cluster-descriptors \
  submodule update --init --recursive --jobs 3 \
  || { step "local submodule clones lack a commit: fetching from their own remotes"; ionice -c3 git submodule update --init --recursive --jobs 3; }
step "build"
ionice -c3 nice -n 10 ./build_metal.sh --enable-ccache
step "build rc 0"
git rev-parse HEAD > $D/COMMIT.t772
