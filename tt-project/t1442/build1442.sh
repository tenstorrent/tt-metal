#!/bin/bash
# t1442: Release build of ltx-rt 74d30a3909cd in this task's own worktree (worktrees/t1442-build), after
# t1140/build1140.sh. The shared build worktree worktrees/t1140-land was removed by the daemon's stray-worktree
# sweep at 13:23 PST 12-07 (daemon.log), which ended broker job 645 in 0.3 s. Submodules from the root's local
# clones; CPUs 24-31 at nice 19 with ccache, at most 8 build jobs (blx04 serves users on 0-15 and 32-47).
# Order o591 (user msg #3897, 12-07): a tree build and the firmware precompile on blx04 run at nice 19 with a low
# job count. precompile_fw (a step of the build) has no jobs option: the 8-CPU affinity is what bounds it.
# Launch: ttp detach --cores 8 build1442 -- bash /home/smarton/fasth3/tt-metal/tt-project/t1442/build1442.sh
set -eo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t1442; W=$P/worktrees/t1442-build
SHA=74d30a3909cd40dedd637b3e458001c13a5e30f0
M=$D/build1442.done; rm -f "$M"
trap 'rc=$?; echo $rc > "$M"; echo "[build1442] $(date "+%F %T %Z") exit $rc"' EXIT
step() { echo "[build1442] $(date '+%F %T %Z') $*"; }
U=/home/smarton/fasth3/tt-metal/.git/modules/tt_metal/third_party
export CCACHE_BASEDIR=$P/worktrees
cd $W
[ "$(git rev-parse HEAD)" = $SHA ] || { step "worktree is not at $SHA"; exit 3; }
step "submodules"
ionice -c3 git -c protocol.file.allow=always -c submodule.tt_metal/third_party/tracy.url=$U/tracy \
  -c submodule.tt_metal/third_party/umd.url=$U/umd \
  -c submodule.tt_metal/third_party/tt-cluster-descriptors.url=$U/tt-cluster-descriptors \
  submodule update --init --recursive --jobs 3 \
  || { step "local submodule clones lack a commit: fetching from their own remotes"; ionice -c3 git submodule update --init --recursive --jobs 3; }
step "build"
CMAKE_BUILD_PARALLEL_LEVEL=${BUILD_JOBS:-8} ionice -c3 taskset -c 24-31 nice -n 19 ./build_metal.sh --enable-ccache
step "build rc 0"
ls build_Release/lib/libtt_metal.so build_Release/lib/_ttnncpp.so > /dev/null
git rev-parse HEAD > $D/COMMIT.build
