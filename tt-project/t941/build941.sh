#!/bin/bash
# t941: submodules + Release build of worktrees/t941 (ltx-rt tip, the Sol op L1 margin, the LightX2V defaults), as t772/build772.sh did.
# Launch: ttp detach build941 --cores 16 -- bash /home/smarton/fasth3/tt-metal/tt-project/t941/build941.sh
set -eo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t941
M=$D/build941.done; rm -f "$M"
trap 'rc=$?; echo $rc > "$M"; echo "[build941] $(date "+%F %T %Z") exit $rc"' EXIT
step() { echo "[build941] $(date '+%F %T %Z') $*"; }
U=/home/smarton/fasth3/tt-metal/.git/modules/tt_metal/third_party
export CCACHE_BASEDIR=$P/worktrees
cd $P/worktrees/t941
step "submodules"
ionice -c3 git -c protocol.file.allow=always -c submodule.tt_metal/third_party/tracy.url=$U/tracy \
  -c submodule.tt_metal/third_party/umd.url=$U/umd \
  -c submodule.tt_metal/third_party/tt-cluster-descriptors.url=$U/tt-cluster-descriptors \
  submodule update --init --recursive --jobs 3 \
  || { step "local submodule clones lack a commit: fetching from their own remotes"; ionice -c3 git submodule update --init --recursive --jobs 3; }
step "build"
ionice -c3 nice -n 10 ./build_metal.sh --enable-ccache
step "build rc 0"
git rev-parse HEAD > $D/COMMIT.t941
