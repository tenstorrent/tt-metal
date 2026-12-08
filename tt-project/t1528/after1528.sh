#!/bin/bash
# FastH3 task 1528: what follows the first proof job of the yyz2-d26u02 picture lane, model-free, from blx04:
#   ttp detach after1528 --idle-ok "waits on the box's broker job" -- bash tt-project/t1528/after1528.sh RC_FILE TAG
# It waits for the first job's rc file (written by `ttp detach` when start1528.sh's job ends), then:
#   0  the clip is done: fetch its record and set its hashes beside the blx04 twin's (fetchflash1528.sh);
#   7  the job stopped on its own time (weight leaves or programs still to build): chain1528.sh sends the same clip
#      again, each job behind the gate, occupancy and holders checks, at most 4 more jobs and none after 50 minutes,
#      then fetches;
#   else  nothing more is sent.
# State: /home/smarton/fasth3/data/t1528/chain/state (one line), chain.log, fetch.log. It always exits 0 with state.
set -uo pipefail
cd /home/smarton/fasth3/tt-metal || exit 2
RCF=${1:?rc file of the first job}; TAG=${2:?tag of the first job}
P=tt-project/harness/bin; E=tt-project/t1528; BOX=yyz2-d26u02; D=/home/smarton/fasth3/data/t1528/chain
mkdir -p $D || exit 2
rm -f $D/state
say() { echo "after1528 $(TZ=America/Los_Angeles date '+%H:%M:%S PST'): $*" | tee -a $D/chain.log; }
end() { echo "$1" > $D/state; say "END $1"; exit 0; }
quiet() { while case $(date +%M) in ?7|?8|?9) true ;; *) false ;; esac; do sleep 15; done; }
STOP=$(( $(date +%s) + 1500 ))
while [ ! -s "$RCF" ]; do
  [ "$(date +%s)" -lt "$STOP" ] || end "failed: no rc file of job 1 ($TAG) after 25 minutes"
  sleep 20
done
rc=$(head -n 1 "$RCF" | tr -dc '0-9-')
say "job 1 ($TAG) rc $rc"
case $rc in
  0) quiet
     BOX1467=$BOX timeout 600 $P/ttp lock --shared $BOX -- bash $E/fetchflash1528.sh bdev1 ex4s-n243-f6-e-s44 $D > $D/fetch.log 2>&1
     frc=$?
     say "fetch rc $frc: $(grep -a '^TWIN' $D/fetch.log | tail -n 1)"
     [ $frc = 0 ] || end "clip done on the box after 1 job, the fetch failed rc $frc (log $D/fetch.log)"
     end "done after 1 job: $(grep -a '^TWIN' $D/fetch.log | tail -n 1)" ;;
  7) echo 1 > $D/n
     CHAIN1528_LAST=$(( $(date +%s) + 3000 )) CHAIN1528_MAX=5 exec bash $E/chain1528.sh ;;
  *) end "failed: job 1 ($TAG) rc $rc (log $(dirname $RCF)/dev$TAG.log)" ;;
esac
