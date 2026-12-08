#!/bin/bash
# FastH3 task 1528: own copy of tt-project/t1467/chain1467.sh at fasth3-opt e586be182c02 for the yyz2-d26u02 picture lane (wrapper bin/job1528.sh,
# sender run1528.sh, gate gate1528.sh, fetch fetchflash1528.sh); it takes no other box. The job script on the box stays tasks/t1467/flash.sh.
# FastH3 task 1467: the HyperFlow Flash twin on a lane box (default yyz2-d26u02) as a model-free chain from blx04.
# Before EACH job: both owners' files say yes (gate1528.sh), no live stream holds the box (ttp occupancy), nobody
# holds a chip (job1528.sh holders, read only). Then one broker job at a time under the exclusive `ttp lock BOX`:
#   run1528.sh own TAG 570 t1467/flash.sh     (tt-device-mcp run-bg ... -t 600 --preemptable; never more)
# A job that stopped on time (rc 7: weight leaves or programs still to build) is sent again with a new tag; rc 0: the
# clip's record is fetched and its hashes are set beside the blx04 twin's (fetchflash1528.sh). No new job starts
# after CHAIN1528_LAST (epoch) or after CHAIN1528_MAX jobs (default 5). Nothing here resets anything, calls
# tt-device-mcp kill or reset, or opens the device outside the broker's job.
#   CHAIN1528_LAST=<epoch> ttp detach chain1528 --idle-ok "waits on the box's broker job" -- bash tt-project/t1528/chain1528.sh
# State: CHAIN1528_DIR (default /home/smarton/fasth3/data/t1528/chain): chain.log, n, <tag>.log, fetch.log and, at
# the end, state (one line: done | cap | max | gate | occupancy | holders | failed ...). It always exits 0 with state.
set -uo pipefail
cd /home/smarton/fasth3/tt-metal || exit 2
P=tt-project/harness/bin; E=tt-project/t1528; BOX=${BOX1467:-yyz2-d26u02}; T=/mnt/raid/smarton/fasth3-dev1452
D=${CHAIN1528_DIR:-/home/smarton/fasth3/data/t1528/chain}; LAST=${CHAIN1528_LAST:?epoch after which no new job starts}
MAX=${CHAIN1528_MAX:-5}; LABEL=bdev1; TOK=ex4s-n243-f6-e-s44
case $LAST in ''|*[!0-9]*) echo "CHAIN1528_LAST: an epoch"; exit 2 ;; esac
case $BOX in yyz2-d26u02) ;; *) echo "BOX1467: this lane is yyz2-d26u02 only"; exit 2 ;; esac
mkdir -p $D || exit 2
rm -f $D/state
say() { echo "chain1528 $(TZ=America/Los_Angeles date '+%H:%M:%S PST'): $*" | tee -a $D/chain.log; }
end() { echo "$1" > $D/state; say "END $1"; exit 0; }
quiet() { while case $(date +%M) in ?7|?8|?9) true ;; *) false ;; esac; do sleep 15; done; }
n=$(cat $D/n 2> /dev/null || echo 0)
# CHAIN1528_ADOPT=TAG: the first round sends nothing; it watches job TAG, which is already in the broker (run1528.sh adopts it)
ADOPT=${CHAIN1528_ADOPT:-}; case $ADOPT in *[!a-z0-9]*) echo "CHAIN1528_ADOPT: a job tag"; exit 2 ;; esac
while :; do
  if [ -n "$ADOPT" ]; then
    TAG=$ADOPT; ADOPT=; quiet
    [ ! -e $D/$TAG.log ] || mv -f $D/$TAG.log $D/$TAG.first
    say "job $n ($TAG) is already in the broker on $BOX: adopted, nothing new is sent"
  else
  [ "$(date +%s)" -lt "$LAST" ] || end "cap: no new job after $(TZ=America/Los_Angeles date -d @$LAST '+%H:%M PST'); $n jobs ran, the clip is not done"
  [ "$n" -lt "$MAX" ] || end "max: $n jobs ran, the clip is not done"
  bash $E/gate1528.sh $BOX $(tail -n 2 /home/smarton/fasth3/data/t1528/own-jobs 2> /dev/null) >> $D/chain.log 2>&1 || end "gate: an owner's file says no before job $((n + 1))"
  $P/ttp occupancy $BOX --step test >> $D/chain.log 2>&1 || end "occupancy: the box is held before job $((n + 1))"
  quiet
  H=$(timeout 150 $P/ttp lock --shared $BOX -- $P/ssh -o BatchMode=yes -o ConnectTimeout=45 $BOX "bash $T/bin/job1528.sh holders hc$n" 2>&1 < /dev/null | tail -n 9 | cut -c1-200)
  echo "$H" >> $D/chain.log
  echo "$H" | grep -q '^holders: none' || end "holders: the chips are held or the box gave no answer before job $((n + 1))"
  bash $E/gate1528.sh $BOX $(tail -n 2 /home/smarton/fasth3/data/t1528/own-jobs 2> /dev/null) > /dev/null 2>&1 || end "gate: an owner's file changed to no before job $((n + 1))"
  n=$((n + 1)); echo $n > $D/n; TAG=fl${n}t$(TZ=America/Los_Angeles date +%H%M)
  say "job $n ($TAG) goes to the broker on $BOX"
  fi
  BOX1467=$BOX RUN1467_QUEUE_S=120 $P/ttp lock $BOX -- timeout -k 10 930 bash $E/run1528.sh own $TAG 570 t1467/flash.sh > $D/$TAG.log 2>&1
  rc=$?
  say "job $n ($TAG) rc $rc: $(grep -aE 'flashtask|job1528 .*(DONE|STOPPED|FAILED|signal)|run1528: (broker|the broker|no )' $D/$TAG.log | tail -n 3 | cut -c1-300 | tr '\n' ' ')"
  case $rc in
    0) break ;;
    7) ;;
    *) end "failed: job $n ($TAG) rc $rc (log $D/$TAG.log)" ;;
  esac
done
quiet
BOX1467=$BOX timeout 600 $P/ttp lock --shared $BOX -- bash $E/fetchflash1528.sh $LABEL $TOK $D > $D/fetch.log 2>&1
frc=$?
say "fetch rc $frc: $(grep -a '^TWIN' $D/fetch.log | tail -n 1)"
[ $frc = 0 ] || end "clip done on the box after $n jobs, the fetch failed rc $frc (log $D/fetch.log)"
end "done after $n jobs: $(grep -a '^TWIN' $D/fetch.log | tail -n 1)"
