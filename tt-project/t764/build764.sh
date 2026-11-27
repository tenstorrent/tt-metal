#!/bin/bash
# t764: submodules + Release builds of worktrees/t764b (ltx-rt + Sol hookup: the "before" tree) and
# worktrees/t764 (plus sparse-ring load balancing #65585: the "after" tree), as t744/build744.sh did.
# Launch: ttp detach build764 --cores 32 -- bash /home/smarton/fasth3/tt-metal/tt-project/t764/build764.sh
set -eo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t764
M=$D/build764.done; rm -f "$M"
trap 'rc=$?; echo $rc > "$M"; echo "[build764] $(date "+%F %T %Z") exit $rc"' EXIT
step() { echo "[build764] $(date '+%F %T %Z') $*"; }
U=/home/smarton/fasth3/tt-metal/.git/modules/tt_metal/third_party
export CCACHE_BASEDIR=$P/worktrees
for t in t764b t764; do
  cd $P/worktrees/$t
  step "$t submodules"
  ionice -c3 git -c protocol.file.allow=always -c submodule.tt_metal/third_party/tracy.url=$U/tracy \
    -c submodule.tt_metal/third_party/umd.url=$U/umd \
    -c submodule.tt_metal/third_party/tt-cluster-descriptors.url=$U/tt-cluster-descriptors \
    submodule update --init --recursive --jobs 3 \
    || { step "local submodule clones lack a commit: fetching from their own remotes"; ionice -c3 git submodule update --init --recursive --jobs 3; }
  step "$t build"
  ionice -c3 ./build_metal.sh --enable-ccache
  step "$t build rc 0"
  git rev-parse HEAD > $D/COMMIT.$t
done
