#!/bin/bash
# t1007: the one device run of the default path (H3_SOL_ATTN unset) on a landing head, ahead of the rows left.
#   god1007.sh <commit> <label> [chain name, default d]   (label: a q* plan with the arm 'default', e.g. qdef4)
# The commit is passed on as 12 characters, the length of run1007.sh's tree-<sha12> folder (job 335 got 11 and found
# no snapshot). A rerun of a label takes a new chain name: the old chain's state file would adopt its ended job.
# first.<label> makes blx04-submit.sh refuse this task's other labels until this chain ends (at most 90 minutes).
# Launch: ttp detach chain1007<name> --idle-ok "waits on the blx04 broker" -- bash <this file> <commit> <label>
D=$(cd "$(dirname "$0")" && pwd); L=${2:?label}; N=${3:-d}
SHA=$(git -C /home/smarton/fasth3/tt-metal rev-parse --short=12 "${1:?commit}^{commit}") || exit 3
trap 'rm -f $D/first.$L' EXIT
touch $D/first.$L
bash $D/prep1007.sh $SHA || exit 3
( while sleep 600; do touch -c $D/first.$L; done ) & K=$!
T1007_OUT=out025 bash $D/chain1007.sh $N $SHA $L; rc=$?
kill $K 2> /dev/null
[ $rc = 0 ] && rc=$(cat $D/chain1007$N.done 2> /dev/null || echo 1)
exit $rc
