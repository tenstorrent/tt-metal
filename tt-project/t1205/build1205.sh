#!/bin/bash
# t1205: submodules + Release build of worktrees/t1205-main (commit ef845e9eb28a of plain tt-metal origin/main, none of our ltx-rt changes),
# as t889/build889.sh did, on CPUs 16-31,48-63 at nice 10 with ccache (blx04 serves users on 0-15 and 32-47).
# Launch: ttp detach build1205 --cores 32 -- bash /home/smarton/fasth3/tt-metal/tt-project/t1205/build1205.sh
set -eo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t1205; W=$P/worktrees/t1205-main
M=$D/build1205.done; rm -f "$M"
trap 'rc=$?; echo $rc > "$M"; echo "[build1205] $(date "+%F %T %Z") exit $rc"' EXIT
step() { echo "[build1205] $(date '+%F %T %Z') $*"; }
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
ionice -c3 taskset -c 16-31,48-63 nice -n 10 ./build_metal.sh --enable-ccache
step "build rc 0"
git rev-parse HEAD > $D/COMMIT.build
