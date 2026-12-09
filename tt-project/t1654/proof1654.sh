#!/bin/bash
# The device proof chain, run on the project host. Start it detached, so the wait on the lane's lock holds no slot:
#   ttp detach <name> --idle-ok "waits on the lane's lock" -- bash <this script>
# It takes the lane's lock for one hold at a time (hold1654.sh, under 600 s), repeats a hold that ran out of time,
# waits a minute when the lock or the box is busy, then fetches the clip records and writes the verdict.
# The last line is `PROOF1654 DONE rc=<n>`: 0 both hash proofs hold, 5 a proof fails, 9 ltx-rt moved off the base.
set -u
P=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1654; D=$P/tt-project/t1654
L=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08; R=/home/smarton/fasth3/data/t1654/out; BASE=a3bcb6465a02
S="ssh -o BatchMode=yes -o ConnectTimeout=15"
proof_say() { echo "proof1654 $(TZ=America/Toronto date '+%H:%M:%S EST'): $*"; }
end=$(($(date +%s) + ${PROOF1654_WALL:-7200})); mkdir -p $R
holds=0; tries=0; rc=1
while [ $holds -lt 4 ] && [ $tries -lt 100 ] && [ $(date +%s) -lt $end ]; do
  tries=$((tries + 1))
  tip=$(git -C $P ls-remote origin refs/heads/ltx-rt | cut -c1-12)
  if [ -n "$tip" ] && [ "$tip" != $BASE ]; then proof_say "ltx-rt is at $tip, not $BASE: rebase the head first"; rc=9; break; fi
  ttp occupancy $L --step test > /dev/null 2>&1
  if [ $? = 75 ]; then proof_say "a live stream holds the box"; rc=75; sleep 60; continue; fi
  ttp lock $L -- bash $D/hold1654.sh; rc=$?
  proof_say "hold try $tries: rc $rc"
  case $rc in 0) break ;; 7) holds=$((holds + 1)) ;; 75|255) sleep 60 ;; *) break ;; esac
done
for a in a-base a-head b-base b-head; do
  mkdir -p $R/t1654-$a
  timeout 300 rsync -a -e "$S" --include='*.json' --include='run.log' --exclude='*' $L:$T/out/t1654-$a/ $R/t1654-$a/ \
    || proof_say "fetch of $a failed"
done
/home/smarton/fasth3/tt-metal/python_env/bin/python $D/verdict1654.py $R > $R/VERDICT.txt 2>&1; v=$?
cat $R/VERDICT.txt
[ $rc != 0 ] || rc=$v
echo "PROOF1654 DONE rc=$rc"; exit $rc
