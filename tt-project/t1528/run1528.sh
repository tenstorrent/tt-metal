#!/bin/bash
# FastH3 task 1528: own copy of tt-project/t1467/run1467.sh at fasth3-opt e586be182c02 (after task 1486's fix 358e9d4faac3) for the
# yyz2-d26u02 picture lane: it queues bin/job1528.sh, reads tt-project/t1528/gate1528.sh and takes no other box. BOX1467 and RUN1467_QUEUE_S keep their names.
# FastH3 task 1467: one device job on a lane box (BOX1467: yyz2-d26u02, the default, or yyz2-d35u08) through tt-buddy's broker there, sent from blx04.
#   run1528.sh clip|build TAG [BUDGET_S] [PLAN|-]   job1528.sh's twin recipe (PLAN default ex4fl-10-f4-eu-s44)
#   run1528.sh own TAG [BUDGET_S] SCRIPT            another task's device command, /mnt/raid/smarton/fasth3-dev1452/tasks/SCRIPT
#   run1528.sh stop TAG                             end that job now: TERM to job1528.sh (the command stops within
#                                                   seconds), or, while it still waits in the queue, a cancel file
# It queues `tt-device-mcp run-bg 'bash $T/bin/job1528.sh ...' -t BUDGET+30 --preemptable` on the box (the job ends by
# itself inside BUDGET_S, at most 570), then reads $T/jobs/_run/TAG/rc and the broker's status by short ssh calls
# every 20 s (none in minutes ending in 7, 8 or 9: tt-buddy's reach check of the Beanfield boxes runs then). It never
# calls tt-device-mcp kill or reset, and nothing here opens the device.
# Call it under the exclusive lock (start1528.sh does):
#   BOX1467=yyz2-d26u02 ttp lock yyz2-d26u02 -- timeout -k 10 1110 bash tt-project/t1528/run1528.sh clip c1 480
# A TERM, INT or HUP here is passed on to the job. A TAG is sent once: a second call with it adopts the job.
# A job that waited in the broker's queue longer than RUN1467_QUEUE_S (60..300, default 300) does not start (rc 75).
# Exit: the job's own code (job1528.sh's header); 96 not sent (3 tries) or no job id; 97 no result read within
# queue wait + BUDGET + 100 s; 98 the broker says the job ended and it left no rc file.
set -uo pipefail
cd /home/smarton/fasth3/tt-metal || exit 2
MODE=${1:?mode}; TAG=${2:?tag}; BUDGET=${3:-570}; ARG=${4:--}; QW=${RUN1467_QUEUE_S:-300}
case "$TAG" in ''|*[!a-z0-9]*) echo "tag: a-z and 0-9 only"; exit 2 ;; esac
case "$BUDGET" in ''|*[!0-9]*) echo "budget: a number"; exit 2 ;; esac
case "$QW" in ''|*[!0-9]*) echo "RUN1467_QUEUE_S: a number"; exit 2 ;; esac
case "$ARG" in ''|/*|*..*|*[!A-Za-z0-9_./,-]*) echo "plan or script: letters, digits, _ . / , - (no .., no leading /)"; exit 2 ;; esac
BOX=${BOX1467:-yyz2-d26u02}; case $BOX in yyz2-d26u02) ;; *) echo "BOX1467: this lane is yyz2-d26u02 only (yyz2-d35u08: tt-project/t1467)"; exit 2 ;; esac
T=/mnt/raid/smarton/fasth3-dev1452; D=$T/jobs/_run/$TAG
rsh() { timeout 45 tt-project/harness/bin/ssh -o BatchMode=yes -o ConnectTimeout=15 $BOX "$1" < /dev/null; }
quiet() { case $(date +%M) in ?7|?8|?9) return 0 ;; esac; return 1; }
# No signal once the job has its result (the rc file) or its pid is no longer job1528.sh: a TERM that reached the
# wrapper 2 s after its script had ended made broker job 049 exit 143 (tt-buddy note 1117a7ba1ad70f6c).
stop() { rsh "if [ -e $D/rc ]; then echo 'run1528: the job has ended (rc file): no signal sent'; exit 0; fi; p=\$(cat $D/jobpid 2> /dev/null); if [ -z \"\$p\" ]; then touch $D/cancel && echo 'run1528: the job has not started: cancel file written'; elif tr '\\0' ' ' < /proc/\$p/cmdline 2> /dev/null | grep -q 'job1528.sh'; then kill -TERM \$p && echo \"run1528: TERM sent to job pid \$p\"; else echo \"run1528: job pid \$p is gone: no signal sent\"; fi"; }
if [ "$MODE" = stop ]; then stop; exit $?; fi
case $MODE in build | clip | own) ;; *) echo "mode: clip, build, own or stop"; exit 2 ;; esac
[ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ] || { echo "budget 150..570 s, never more"; exit 2; }
[ "$QW" -ge 60 ] && [ "$QW" -le 300 ] || { echo "RUN1467_QUEUE_S: 60..300"; exit 2; }
[ $MODE != own ] || [ "$ARG" != - ] || { echo "own: name the script under $T/tasks"; exit 2; }
TO=$((BUDGET + 30))
while quiet; do sleep 15 & wait $!; done
NA=$(($(date +%s) + QW))
SUB="mkdir -p $T/jobs/_run && if ! mkdir $D 2> /dev/null; then echo adopted; else cd $T && tt-device-mcp run-bg 'bash $T/bin/job1528.sh $MODE $TAG $BUDGET $ARG $NA' -w $T -t $TO --preemptable > $D/submit 2>&1; grep -oE 'Job [0-9]+' $D/submit | head -n 1 | tr -dc 0-9 > $D/jobid; echo started; fi; echo \"id \$(cat $D/jobid 2> /dev/null)\"; head -c 300 $D/submit 2> /dev/null"
ok=0
for try in 1 2 3; do
  out=$(rsh "$SUB" 2>&1) && { ok=1; break; }
  echo "run1528: send try $try failed: $(echo "$out" | tail -n 1 | cut -c1-160)"
  sleep 20
done
[ $ok = 1 ] || exit 96
echo "run1528: $MODE $TAG (-t $TO, start limit $QW s) $(echo $out | cut -c1-200)"
ID=$(echo "$out" | sed -n 's/^id //p' | head -n 1 | tr -dc 0-9)
[ -n "$ID" ] || { echo "run1528: no broker job id (read $D/submit on the box; send it again with a new tag)"; exit 96; }
# our own broker ids, for gate1528.sh: tt-buddy's list reads a running broker job's python as an outside holder
mkdir -p /home/smarton/fasth3/data/t1528 && echo "$ID" >> /home/smarton/fasth3/data/t1528/own-jobs
trap 'echo "run1528: stop asked"; stop' TERM INT HUP
t0=$(date +%s); rc=; gone=0; no=0
while :; do
  sleep 20 &
  wait $!
  [ $(($(date +%s) - t0)) -gt $((QW + BUDGET + 100)) ] && break
  if bash tt-project/t1528/gate1528.sh $BOX $(tail -n 2 /home/smarton/fasth3/data/t1528/own-jobs 2> /dev/null) > /dev/null 2>&1; then no=0; else no=$((no + 1)); [ $no -ne 3 ] || { echo "run1528: an owner's file says no for a minute: the job is asked to stop"; stop; }; fi
  quiet && continue
  r=$(rsh "cat $D/rc 2> /dev/null; echo; tt-device-mcp status -j $ID 2>&1 | grep -E '^(Status|Exit):'" 2> /dev/null) || continue
  c=$(echo "$r" | head -n 1 | tr -cd '0-9' | head -c 3)
  [ -n "$c" ] && { rc=$c; break; }
  # the broker's line may carry a suffix ("Status:  running  [PREEMPTABLE 10min]"): the first word is the state
  st=$(echo "$r" | sed -n 's/^Status: *\([A-Za-z_-]*\).*/\1/p' | head -n 1 | tr 'A-Z' 'a-z')
  case $st in
    queued | running | pending | waiting | starting | '') gone=0 ;;
    *)
      gone=$((gone + 1))
      if [ $gone -ge 2 ]; then
        rc=$(echo "$r" | sed -n 's/^Exit: *//p' | head -n 1 | tr -cd '0-9' | head -c 3); rc=${rc:-98}
        [ "$rc" != 0 ] || rc=98
        echo "run1528: the broker says job $ID is $st and it left no rc file"
        break
      fi ;;
  esac
done
for try in 1 2 3; do
  while quiet; do sleep 15 & wait $!; done
  rsh "tail -c 6000 $D/log 2> /dev/null || tt-device-mcp logs $ID 2>&1 | tail -c 3000; tt-device-mcp status -j $ID 2>&1 | grep -E '^(Status|Exit|Runtime):' | tr '\n' ' '; echo" 2> /dev/null && break
  sleep 20
done
[ -n "$rc" ] || { echo "run1528: no result read within $((QW + BUDGET + 100)) s (broker job $ID)"; exit 97; }
echo "run1528: broker job $ID, rc $rc"
exit "$rc"
