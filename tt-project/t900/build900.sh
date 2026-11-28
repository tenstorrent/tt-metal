#!/bin/bash
# t900: local CPU build of worktree t900 (host C++ of the sparse ring op changed by #871's commits it carries).
# Launched with: ttp detach build900 --cores 16 -- bash tt-project/t900/build900.sh
set -eo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t900
M=$D/build900.done; rm -f "$M"
trap 'rc=$?; echo $rc > "$M"; echo "[build900] $(date "+%F %T %Z") exit $rc"' EXIT
U=/home/smarton/fasth3/tt-metal/.git/modules/tt_metal/third_party
export CCACHE_BASEDIR=$P/worktrees
cd $P/worktrees/t900
ionice -c3 git -c protocol.file.allow=always -c submodule.tt_metal/third_party/tracy.url=$U/tracy \
  -c submodule.tt_metal/third_party/umd.url=$U/umd \
  -c submodule.tt_metal/third_party/tt-cluster-descriptors.url=$U/tt-cluster-descriptors \
  submodule update --init --recursive --jobs 3 || ionice -c3 git submodule update --init --recursive --jobs 3
ionice -c3 ./build_metal.sh --enable-ccache
git rev-parse HEAD > $D/COMMIT.t900
