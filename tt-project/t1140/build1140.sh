#!/bin/bash
# t1140: submodules + Release build of worktrees/t1140-land (ltx-rt after the weekly main merge 0a817e50a13a, plus the
# Python-only commit of task #1140), as t1108/build1108.sh did, on CPUs 24-31,48-63 at nice 19 (16-23 stay with the CPU reference runs) with ccache (blx04 serves
# users on 0-15 and 32-47). Launch: ttp detach --cores 24 build1140 -- bash /home/smarton/fasth3/tt-metal/tt-project/t1140/build1140.sh
set -eo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t1140; W=$P/worktrees/t1140-land
M=$D/build1140.done; rm -f "$M"
trap 'rc=$?; echo $rc > "$M"; echo "[build1140] $(date "+%F %T %Z") exit $rc"' EXIT
step() { echo "[build1140] $(date '+%F %T %Z') $*"; }
U=/home/smarton/fasth3/tt-metal/.git/modules/tt_metal/third_party
export CCACHE_BASEDIR=$P/worktrees
cd $W
step "submodules"
# The tip's umd pin (d89e5207, branch ltxrt/parallel-open-1130 of the weekly main merge 47da4f5379dd) is not on GitHub's
# tt-umd nor in the root's clone (first try of 05:16 PST 12-02 ended 128 here): it is read from the merge tree's clone.
UMD=d89e520766e98a10016df312200b6d4f3833ed60; MT=/home/smarton/ltxrt-merge-1130/.git/modules/tt_metal/third_party/umd
if [ "$(git ls-tree HEAD tt_metal/third_party/umd | awk '{print $3}')" = $UMD ] && [ -e tt_metal/third_party/umd/.git ] \
   && ! git -C tt_metal/third_party/umd cat-file -e $UMD 2>/dev/null; then
  git -c protocol.file.allow=always -C tt_metal/third_party/umd fetch --no-tags $MT $UMD
fi
ionice -c3 git -c protocol.file.allow=always -c submodule.tt_metal/third_party/tracy.url=$U/tracy \
  -c submodule.tt_metal/third_party/umd.url=$U/umd \
  -c submodule.tt_metal/third_party/tt-cluster-descriptors.url=$U/tt-cluster-descriptors \
  submodule update --init --recursive --jobs 3 \
  || { step "local submodule clones lack a commit: fetching from their own remotes"; ionice -c3 git submodule update --init --recursive --jobs 3; }
step "build"
ionice -c3 taskset -c 24-31,48-63 nice -n 19 ./build_metal.sh --enable-ccache
step "build rc 0"
git rev-parse HEAD > $D/COMMIT.build
