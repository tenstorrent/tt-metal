#!/bin/bash
# t871: local CPU build of the worktree (host C++ changed by 72f1222b6c4). Launched with
# ttp detach build871 --cores 16 -- bash tt-project/t871/build871.sh
set -eo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t871
M=$D/build871.done; rm -f "$M"
trap 'rc=$?; echo $rc > "$M"; echo "[build871] $(date "+%F %T %Z") exit $rc"' EXIT
U=/home/smarton/fasth3/tt-metal/.git/modules/tt_metal/third_party
export CCACHE_BASEDIR=$P/worktrees
cd $P/worktrees/t871
ionice -c3 git -c protocol.file.allow=always -c submodule.tt_metal/third_party/tracy.url=$U/tracy \
  -c submodule.tt_metal/third_party/umd.url=$U/umd \
  -c submodule.tt_metal/third_party/tt-cluster-descriptors.url=$U/tt-cluster-descriptors \
  submodule update --init --recursive --jobs 3 || ionice -c3 git submodule update --init --recursive --jobs 3
ionice -c3 ./build_metal.sh --enable-ccache
git rev-parse HEAD > $D/COMMIT.t871
