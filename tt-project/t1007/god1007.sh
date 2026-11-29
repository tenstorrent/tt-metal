#!/bin/bash
# t1007: the one device run of the default path (H3_SOL_ATTN unset) on a landing head, ahead of the rows left.
#   god1007.sh <commit> <label>   (label: a q* plan with the arm 'default', e.g. qdef4)
# first.<label> makes blx04-submit.sh refuse this task's other labels until this chain ends (at most 90 minutes).
# Launch: ttp detach chain1007d --idle-ok "waits on the blx04 broker" -- bash <this file> <commit> <label>
D=$(cd "$(dirname "$0")" && pwd); SHA=${1:?commit}; L=${2:?label}
trap 'rm -f $D/first.$L' EXIT
touch $D/first.$L
bash $D/prep1007.sh $SHA || exit 3
( while sleep 600; do touch -c $D/first.$L; done ) & K=$!
T1007_OUT=out025 bash $D/chain1007.sh d $SHA $L; rc=$?
kill $K 2> /dev/null
[ $rc = 0 ] && rc=$(cat $D/chain1007d.done 2> /dev/null || echo 1)
exit $rc
