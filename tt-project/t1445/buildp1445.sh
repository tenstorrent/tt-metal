#!/bin/bash
# t1445: Release build of the ltx-rt port head for arms S and O, in this task's own detached worktree outside
# the project root (/home/smarton/fasth3/data/t1445/port/build), after t1140/build1140.sh and t1442/build1442.sh.
# Why: the shared build worktree worktrees/t1140-land was removed by the daemon's stray-worktree sweep at
# 13:23 PST 12-07 (daemon.log), and the sweep does not scan folders outside the project root.
# Submodules from the root's local clones; CPUs 24-31,48-63 at nice 19 with ccache (blx04 serves users on
# 0-15 and 32-47).
# Launch: ttp detach --cores 24 buildp1445 -- bash /home/smarton/fasth3/tt-metal/tt-project/t1445/buildp1445.sh
set -eo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1445; W=$R/port/build
SHA=${1:-8dd303a1d6d00ff8ee3591d00d04ca2434395196}
M=$R/port/build.done; rm -f "$M"
trap 'rc=$?; echo $rc > "$M"; echo "[buildp1445] $(date "+%F %T %Z") exit $rc"' EXIT
step() { echo "[buildp1445] $(date '+%F %T %Z') $*"; }
U=/home/smarton/fasth3/tt-metal/.git/modules/tt_metal/third_party
export CCACHE_BASEDIR=$R/port
[ -e $W/.git ] || { step "worktree"; git -C /home/smarton/fasth3/tt-metal worktree add --detach $W $SHA; }
cd $W
[ "$(git rev-parse HEAD)" = $SHA ] || { step "worktree is not at $SHA"; exit 3; }
step "submodules"
ionice -c3 git -c protocol.file.allow=always -c submodule.tt_metal/third_party/tracy.url=$U/tracy \
  -c submodule.tt_metal/third_party/umd.url=$U/umd \
  -c submodule.tt_metal/third_party/tt-cluster-descriptors.url=$U/tt-cluster-descriptors \
  submodule update --init --recursive --jobs 3 \
  || { step "local submodule clones lack a commit: fetching from their own remotes"; ionice -c3 git submodule update --init --recursive --jobs 3; }
step "build"
# Order o591 (user msg #3897, 14:14 PST 12-07): a tree build on blx04 runs at nice 19 with a low job count.
CMAKE_BUILD_PARALLEL_LEVEL=${BUILD_JOBS:-8} ionice -c3 taskset -c 24-31,48-63 nice -n 19 ./build_metal.sh --enable-ccache
step "build rc 0"
ls build_Release/lib/libtt_metal.so build_Release/lib/_ttnncpp.so ttnn/ttnn/_ttnn.so > /dev/null
git rev-parse HEAD > $R/port/COMMIT.build
