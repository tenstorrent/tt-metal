#!/bin/bash
# warm-node.sh: a node's cold-start step, with no device use. Reads the converted weights and every tree's kernel
# cache from /data into this node's page cache, so the node's first full-model job loads them from memory. Without
# it a 10 min job cannot load the model on a new node (job 240694 on bh-glx-120-a09u02: transformer 262 s, text
# encoder over 200 s, exit 124; a warm node loads all four models in about 30 s). Submit before a node's first job:
#   tt-project/exabox/submit.sh <worktree> tt-project/exabox/jobs/warm-node.sh --node <node> --time 10 --repeat 3
# Exit 0 = everything read; 75 = out of time, what was read stays in memory and the repeat goes on.
# The folders come from fh-h3-env.sh, the one place that says where the full-model jobs read them.
. $FH_BIN/fh-h3-env.sh
fh_h3_env $FH_TREE_DIR || { echo "[warm] tree or weights not ready"; exit 3; }
dirs=${FH_WARM_DIRS:-"$TT_DIT_CACHE_DIR $(dirname $TT_METAL_CACHE)"}
t0=$(date +%s); left=$((FH_DEADLINE - t0 - 15))
echo "[warm] $(hostname -s): reading $dirs, up to $left s; $(free -g | sed -n 2p)"
find $dirs -type f -print0 2>/dev/null | timeout $left xargs -0 -r -P 16 -n 8 cat > /dev/null; rc=$?
echo "[warm] read ended rc=$rc after $(( $(date +%s) - t0 )) s; $(free -g | sed -n 2p)"
case $rc in 0) echo "WARM_EXIT=0"; exit 0;; 124) echo "WARM_EXIT=75"; exit 75;; *) echo "WARM_EXIT=1"; exit 1;; esac
