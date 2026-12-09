#!/usr/bin/env bash
# after1656.sh <rc file to wait for> [max wait s]: waits for the rows job of the fac pair (rowslane1656.sh) to end,
# then runs the rest of the cheap checks with the frames kept on the lane: c2's records and seconds, the rows of every
# pair in place on the lane under its lock, c3 (qkv), its rows. Launch: ttp detach c1656b --idle-ok "waits on the lane
# lock" -- tt-project/t1656/after1656.sh <run dir>/rl1656fac3.rc
set -u
rc=${1:?rc file}; max=${2:-2400}; t0=$(date +%s)
while [ ! -e "$rc" ] && [ $(( $(date +%s) - t0 )) -lt "$max" ]; do sleep 20; done
echo "after1656 $(TZ=America/Toronto date +%H:%M:%S) EST: $rc $( [ -e "$rc" ] && cat "$rc" || echo 'not there, time limit' ); starting the chain in place"
cd /home/smarton/fasth3/tt-metal/tt-project/worktrees/t1656 || exit 2
INPLACE1656=1 BOX1656=${BOX1656:-yyz2-d30u08} exec tt-project/t1656/chain1656.sh c2 pic c3 pic
