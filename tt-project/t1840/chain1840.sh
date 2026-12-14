#!/bin/bash
# Task 1840: the device jobs on yyz2-c21u08, in order, each one broker job of at most 600 s (run1840.sh on the box):
#   p0  private kernel root, define 2 (the twin): fills the private kernel cache, a warm-up and one row clip per kind
#       (ran 21:10 PST 12-13 under the box lock, before the broker was there)
#   b0  private root, define 8194 (max pass skipped): compiles its dense attention kernels, the same clips
#   ab  the picture job, both arms in one job: the twin (define 2) then the arm (define 8194), each its own process:
#       text seeds 42-44 and first + last seeds 42-44 behind a warm-up clip per kind, from the same noise
# Route (updates 21:15 and 21:20 PST 12-13): tt-buddy installed its device broker on the box; a job goes through it
# (tt-device-mcp run-bg -t 600 --preemptable), never under the box lock alone and never queued on that lock. No
# broker answer: a check every 3 minutes, 60 minutes at most.
# A job stopped on its time (rc 7) is sent once more under a new name (finished clips are skipped).
# A job that has an .rc file under $OUT is not sent again, so the chain can be started again after a stop.
# A signal to this chain (TERM, INT, HUP) never stops a job the broker has: the chain waits for its end, records its
# rc and its box seconds, and sends no further job (exit 75).
# Usage: chain1840.sh [job ...]   (default: p0 b0 ab)
set -u
BOX=yyz2-c21u08
T=/mnt/raid/smarton/fasth3-c21u08
Q=$T/t1840
H=/home/smarton/fasth3/tt-metal/tt-project/harness/bin
OUT=/home/smarton/fasth3/data/flash-skipmax/chain
SSH="ssh -n -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30 -o ServerAliveCountMax=4"
mkdir -p $OUT
STOP=
trap 'STOP=1; echo "chain1840: a signal: a job the broker has is left to end by itself, no further job is sent"' TERM INT HUP
nap() { sleep $1 & wait $!; }
now() { TZ=America/Los_Angeles date '+%H:%M:%S PST'; }

job() { # <name>
  local name=$1 rc t0 s id i
  if [ -e $OUT/$name.rc ]; then
    echo "chain1840: $name ran before, rc $(cat $OUT/$name.rc)"
    return "$(cat $OUT/$name.rc)"
  fi
  for i in $(seq 1 21); do
    [ -z "$STOP" ] || return 75
    timeout 45 $SSH $BOX "timeout 20 tt-device-mcp status 1 > /dev/null 2>&1" && break
    [ $i -lt 21 ] || { echo "chain1840: $name not sent: no broker answer on $BOX in 60 min"; return 75; }
    echo "chain1840: no broker answer on $BOX ($(now)), next check in 3 min"
    nap 180
  done
  ttp occupancy $BOX --step test > /dev/null || { echo "chain1840: $name not sent: a stream holds the box"; return 75; }
  $H/fasth3-warm-cover $BOX > /dev/null || { echo "chain1840: $name not sent: fasth3-warm-cover says no"; return 75; }
  t0=$(date +%s)
  $SSH $BOX "rm -f $Q/jobs/$name.rc; cd $Q && tt-device-mcp run-bg -w $Q -e $Q/job.env -t 600 --preemptable 'bash $Q/run1840.sh $name'" > $OUT/$name.submit 2>&1
  id=$(grep -o -E "Job [0-9]+" $OUT/$name.submit | head -n 1 | awk '{print $2}')
  [ -n "$id" ] || { echo "chain1840: the broker took no job $name: $(tr '\n' ' ' < $OUT/$name.submit | cut -c1-240)"; return 75; }
  echo "$name $id $(now)" >> $OUT/jobs.txt
  echo "chain1840: $name sent, broker job $id ($(now))"
  rc=
  for i in $(seq 1 200); do   # 50 min at most, the wait in the broker's queue included
    nap 15
    rc=$($SSH $BOX "cat $Q/jobs/$name.rc" 2> /dev/null) && [ -n "$rc" ] && break
    rc=
    if [ $((i % 8)) = 0 ]; then
      $SSH $BOX "tt-device-mcp status -j $id" > $OUT/$name.status 2>&1
      if grep -q -i -E "^Status: *(completed|failed|killed|cancel|timeout|preempt)" $OUT/$name.status; then
        nap 5; rc=$($SSH $BOX "cat $Q/jobs/$name.rc" 2> /dev/null); break
      fi
    fi
  done
  nap 3
  $SSH $BOX "tt-device-mcp status -j $id" > $OUT/$name.status 2>&1
  $SSH $BOX "cat $Q/jobs/$name.log" > $OUT/$name.log.run 2> /dev/null
  s=$(grep -ao 'after [0-9]* s' $OUT/$name.log.run | awk '{s += $2} END {print s + 0}')
  echo "chain1840: $name (broker job $id) rc ${rc:-none}, $s s on the device, $(($(date +%s) - t0)) s with the queue wait ($(now)); broker: $(grep -i -E '^(Status|Exit):' $OUT/$name.status | tr '\n' ' ' | cut -c1-80)"
  [ "$s" -gt 0 ] && $H/fasth3-box-hours add $BOX 1840 "$s" "flash skip-max picture rows: job $name (broker job $id)" > /dev/null
  if [ -z "$rc" ]; then   # no state from the job: the broker ended it (its time limit, a preemption) or the box is not reached
    if grep -q -i -E "^Status: *(killed|timeout|preempt)" $OUT/$name.status; then rc=7; else
      mv -f $OUT/$name.log.run $OUT/$name.log.none.$t0; echo "chain1840: $name gave no state: look at $OUT/$name.status"; return 75; fi
  fi
  if [ $rc = 75 ] || [ $rc = 76 ]; then   # not started (lane closed, host load, chips held, soak): no .rc file
    mv -f $OUT/$name.log.run $OUT/$name.log.rc$rc.$t0; return 75
  fi
  mv -f $OUT/$name.log.run $OUT/$name.log
  echo $rc > $OUT/$name.rc
  return $rc
}

[ $# -gt 0 ] || set -- p0 b0 ab
rc=0
for j in "$@"; do
  case $j in
    p0) job p0; rc=$?
      [ $rc != 7 ] || { job p0-2; rc=$?; }
      [ $rc = 0 ] || [ $rc = 75 ] || { echo "chain1840: the twin from the private root does not run (rc $rc): stop"; exit 6; } ;;
    b0) job b0; rc=$?
      [ $rc != 7 ] || { job b0-2; rc=$?; }
      [ $rc = 0 ] || [ $rc = 75 ] || { echo "chain1840: the skip-max arm does not run (rc $rc): stop"; exit 6; } ;;
    ab) job ab; rc=$?
      [ $rc != 7 ] || { job ab-2; rc=$?; }
      [ $rc != 7 ] || { job ab-3; rc=$?; } ;;
    *) echo "chain1840: no job $j"; exit 2 ;;
  esac
  [ $rc = 75 ] && { echo "chain1840: stopped at $j: not started or signalled, start the chain again"; exit 75; }
  [ $rc = 0 ] || { echo "chain1840: $j ended rc $rc: stop"; exit $rc; }
done
echo "chain1840: end"
