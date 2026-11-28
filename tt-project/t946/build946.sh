#!/bin/bash
# t946: local CPU build of worktree t946 (ltx-rt 5cb1f0c2f2e C++ + the H3_SOL_POOLED switch), for the blx04 job.
# Launched with: ttp detach build946 --cores 16 -- bash tt-project/t946/build946.sh
set -eo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t946
M=$D/build946.done; rm -f "$M"
trap 'rc=$?; echo $rc > "$M"; echo "[build946] $(date "+%F %T %Z") exit $rc"' EXIT
U=/home/smarton/fasth3/tt-metal/.git/modules/tt_metal/third_party
export CCACHE_BASEDIR=$P/worktrees
cd $P/worktrees/t946
ionice -c3 git -c protocol.file.allow=always -c submodule.tt_metal/third_party/tracy.url=$U/tracy \
  -c submodule.tt_metal/third_party/umd.url=$U/umd \
  -c submodule.tt_metal/third_party/tt-cluster-descriptors.url=$U/tt-cluster-descriptors \
  submodule update --init --recursive --jobs 3 || ionice -c3 git submodule update --init --recursive --jobs 3
ionice -c3 ./build_metal.sh --enable-ccache
git rev-parse HEAD > $D/COMMIT.t946
