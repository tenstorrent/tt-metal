#!/bin/bash
# t889: submodules + Release build of worktrees/t889 (the ltx-rt landing head of main's #66705, whose program
# factory is host C++), as t857/build857.sh did, on CPUs 48-63 at nice 19 with ccache (blx04 serves users on 0-15
# and 32-47).
# Launch: ttp detach build889 --cores 16 -- bash /home/smarton/fasth3/tt-metal/tt-project/t889/build889.sh
set -eo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t889; W=$P/worktrees/t889
M=$D/build889.done; rm -f "$M"
trap 'rc=$?; echo $rc > "$M"; echo "[build889] $(date "+%F %T %Z") exit $rc"' EXIT
step() { echo "[build889] $(date '+%F %T %Z') $*"; }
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
ionice -c3 taskset -c 48-63 nice -n 19 ./build_metal.sh --enable-ccache
step "build rc 0"
git rev-parse HEAD > $D/COMMIT.build
