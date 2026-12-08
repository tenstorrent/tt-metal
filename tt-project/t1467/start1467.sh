#!/bin/bash
# FastH3 task 1467: start ONE device job on a lane box (BOX1467: yyz2-d26u02, the default, or yyz2-d35u08) through tt-buddy's broker, from a worker
# run on blx04 (it needs the run's $TTP_RUN_DIR for `ttp detach`), from the project root:
#   bash tt-project/t1467/start1467.sh clip|build TAG [BUDGET_S, at most 570] [PLAN]
#   bash tt-project/t1467/start1467.sh own TAG BUDGET_S SCRIPT     SCRIPT under /mnt/raid/smarton/fasth3-dev1452/tasks
# Order: both owners' files say yes (gate1467.sh), no live stream holds the box (ttp occupancy), nobody holds a chip
# (read only, on the box), then the job is queued in the broker and watched, detached, under the exclusive
# `ttp lock BOX` (one FastH3 job at a time); it ends by itself. It prints the job's retry_when.
# Nothing here resets or changes a setting of the box, and nothing opens the device outside the broker's job.
# Exit 1: gate says no; 4: chips held or no answer from the box; 75: the box is held (occupancy or the lock).
set -uo pipefail
cd /home/smarton/fasth3/tt-metal || exit 2
MODE=${1:?clip, build or own}; TAG=${2:?job tag}; BUDGET=${3:-570}; ARG=${4:--}; QW=${RUN1467_QUEUE_S:-300}
case $MODE in build|clip|own) ;; *) echo "clip, build or own"; exit 2 ;; esac
case $TAG in ''|*[!a-z0-9]*) echo "job tag: a-z and 0-9 only"; exit 2 ;; esac
case $ARG in ''|/*|*..*|*[!A-Za-z0-9_./,-]*) echo "plan or script: letters, digits, _ . / , - (no .., no leading /)"; exit 2 ;; esac
case $BUDGET in ''|*[!0-9]*) echo "budget in seconds"; exit 2 ;; esac
[ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ] || { echo "budget 150..570 s, never more"; exit 2; }
case $QW in ''|*[!0-9]*) echo "RUN1467_QUEUE_S: a number"; exit 2 ;; esac
[ "$QW" -ge 60 ] && [ "$QW" -le 300 ] || { echo "RUN1467_QUEUE_S: 60..300"; exit 2; }
[ $MODE != own ] || [ "$ARG" != - ] || { echo "own: name the script under /mnt/raid/smarton/fasth3-dev1452/tasks"; exit 2; }
[ -n "${TTP_RUN_DIR:-}" ] || { echo "start1467: run it inside a worker run (TTP_RUN_DIR)"; exit 2; }
BOX=${BOX1467:-yyz2-d26u02}; case $BOX in yyz2-d26u02|yyz2-d35u08) ;; *) echo "BOX1467: yyz2-d26u02 or yyz2-d35u08"; exit 2 ;; esac
P=tt-project/harness/bin; E=tt-project/t1467; T=/mnt/raid/smarton/fasth3-dev1452
bash $E/gate1467.sh $BOX || exit 1
$P/ttp occupancy $BOX --step test || { echo "start1467: not started (ttp occupancy says the box is held)"; exit 75; }
# no ssh of ours in the minutes of tt-buddy's reach check (minutes ending in 7, 8, 9)
while case $(date +%M) in ?7|?8|?9) true ;; *) false ;; esac; do sleep 15; done
H=$(timeout 150 $P/ttp lock --shared $BOX -- $P/ssh -o BatchMode=yes -o ConnectTimeout=45 $BOX "bash $T/bin/job1467.sh holders h$TAG" 2>&1 < /dev/null | tail -n 9 | cut -c1-200)
echo "$H"
echo "$H" | grep -q '^holders: none' || { echo "start1467: not started (the chips are held, another job of ours has the lock, or the box gave no answer)"; exit 4; }
bash $E/gate1467.sh $BOX > /dev/null || { echo "start1467: not started (an owner's file changed to no)"; exit 1; }
NOW=$(TZ=America/Los_Angeles date '+%H:%M PST %m-%d')
$P/ttp note "$NOW: device job $MODE $TAG ($BUDGET s, ${ARG}) goes to tt-buddy's broker on $BOX under the exclusive lock; both owners' files say yes; holders none." > /dev/null 2>&1
BOX1467=$BOX RUN1467_QUEUE_S=$QW $P/ttp detach dev$TAG --idle-ok "waits on the box's broker job" -- $P/ttp lock $BOX -- \
  timeout -k 10 $((QW + BUDGET + 240)) bash $E/run1467.sh $MODE $TAG $BUDGET $ARG
