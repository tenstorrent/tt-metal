#!/bin/bash
# FastH3 task 1452: one device job on yyz2-d35u08 that a lost ssh link does not cut.
#   run1452.sh build|clip TAG [BUDGET_S] [PLAN]   start job1452e.sh on the box in a session of its own, then read its
#                                          result (PLAN: job1452e.sh's plan token, default ex4fl-10-f4-eu-s44)
#   run1452.sh stop TAG                    end that job now (TERM to job1452e.sh: the render stops within seconds)
# Why: the access bridge's ports to the Beanfield boxes dropped twice in 5 minutes on 12-07 (16:36-16:42 PST), each
# time for under a minute. A job in the foreground of an ssh call gets HUP then and stops. Here the job keeps running
# on the box, ends by its own time limit as before (job1452e.sh) and writes its output and exit code to
# $T/jobs/_run/TAG/{log,rc,jobpid}; this side reads them by short calls every 20 s.
# Call it under the exclusive lock: ttp lock yyz2-d35u08 -- timeout -k 10 720 bash tt-project/t1452/run1452.sh clip c1 570
# A TERM, INT or HUP here is passed on to the job. A TAG is started once: a second call with it adopts the job.
# Exit: the job's own code; 96 not started (3 tries); 97 no result read within BUDGET + 100 s (the job has ended by
# its own limit by then: read $T/jobs/_run/TAG/rc).
set -uo pipefail
cd /home/smarton/fasth3/tt-metal || exit 2
MODE=${1:?mode}; TAG=${2:?tag}; BUDGET=${3:-570}; PLAN=${4:-}
case "$TAG" in *[!a-z0-9]*) echo "tag: a-z and 0-9 only"; exit 2 ;; esac
case "$BUDGET" in *[!0-9]*) echo "budget: a number"; exit 2 ;; esac
case "$PLAN" in *[!a-z0-9,-]*) echo "plan: tokens of a-z, 0-9 and -, joined by commas"; exit 2 ;; esac
BOX=yyz2-d35u08; T=/mnt/raid/smarton/fasth3-dev1452; D=$T/jobs/_run/$TAG
rsh() { timeout 45 tt-project/harness/bin/ssh -o BatchMode=yes -o ConnectTimeout=15 $BOX "$1" < /dev/null; }
stop() { rsh "p=\$(cat $D/jobpid 2> /dev/null); [ -n \"\$p\" ] && kill -TERM \$p && echo \"run1452: TERM sent to job pid \$p\""; }
if [ "$MODE" = stop ]; then stop; exit $?; fi
case $MODE in build | clip | holders) ;; *) echo "mode: build, clip, holders or stop"; exit 2 ;; esac
[ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ] || { echo "budget 150..570 s, never more"; exit 2; }
START="mkdir -p $T/jobs/_run && if ! mkdir $D 2> /dev/null; then echo adopted; else setsid nohup bash -c 'bash $T/bin/job1452e.sh $MODE $TAG $BUDGET $PLAN > $D/log 2>&1 & echo \$! > $D/jobpid; wait \$!; echo \$? > $D/rc' < /dev/null > /dev/null 2>&1 & sleep 1; echo started; fi; cat $D/jobpid"
ok=0
for try in 1 2 3; do
  out=$(rsh "$START" 2>&1) && { ok=1; break; }
  echo "run1452: start try $try failed: $(echo "$out" | tail -n 1 | cut -c1-160)"
  sleep 20
done
[ $ok = 1 ] || exit 96
echo "run1452: $MODE $TAG $(echo $out | cut -c1-60)"
trap 'echo "run1452: stop asked"; stop' TERM INT HUP
t0=$(date +%s); rc=
while :; do
  sleep 20 &
  wait $!
  r=$(rsh "cat $D/rc" 2> /dev/null) && [ -n "$r" ] && { rc=$(echo "$r" | tr -cd '0-9' | head -c 3); break; }
  [ $(($(date +%s) - t0)) -gt $((BUDGET + 100)) ] && break
done
for try in 1 2 3; do
  rsh "tail -c 6000 $D/log" 2> /dev/null && break
  sleep 20
done
[ -n "$rc" ] || { echo "run1452: no result read within $((BUDGET + 100)) s"; exit 97; }
exit "$rc"
