#!/bin/bash
# Task 1840: the device jobs on yyz2-c21u08, one hold of the box lock of at most 600 s each (bodies 570 s), in order:
#   p0  private kernel root, define 2 (the twin): fills the private kernel cache, a warm-up and one row clip per kind
#   b0  private root, define 8194 (max pass skipped): compiles its dense attention kernels, the same clips
#   ab  the picture job, both arms in one hold: the twin (define 2) then the arm (define 8194), each its own process:
#       text seeds 42-44 and first + last seeds 42-44 behind a warm-up clip per kind, from the same noise
# A job stopped on its budget (rc 7) is sent once more under a new name (finished clips are skipped).
# A job that has an .rc file under $OUT is not sent again, so the chain can be started again after a stop.
# A signal to this chain (TERM, INT, HUP) never stops a running device job: the job runs in a session of its own,
# the chain waits for its end, records its rc and its box seconds, and sends no further job (exit 75).
# Usage: chain1840.sh [job ...]   (default: p0 b0 ab)
set -u
BOX=yyz2-c21u08
T=/mnt/raid/smarton/fasth3-c21u08
Q=$T/t1840
H=/home/smarton/fasth3/tt-metal/tt-project/harness/bin
OUT=/home/smarton/fasth3/data/flash-skipmax/chain
E=served-sol5d1-79d8c58b378a-a29b7b89691c
TX=st1s-n243-f4-t; FL=ex4s-n243-f4-e
COLD=w$TX-s42-d3,$TX-s42-d3,w$FL-s42-d3,$FL-s42-d3
PLAN=w$TX-s42-d3,$TX-s42-d3,$TX-s43-d3,$TX-s44-d3,w$FL-s42-d3,$FL-s42-d3,$FL-s43-d3,$FL-s44-d3
mkdir -p $OUT
STOP=
trap 'STOP=1; echo "chain1840: a signal: the running job is left to end by itself, no further job is sent"' TERM INT HUP

job() { # <name> <command on the box>
  local name=$1 cmd=$2 rc t0 s jp
  if [ -e $OUT/$name.rc ]; then
    echo "chain1840: $name ran before, rc $(cat $OUT/$name.rc)"
    return "$(cat $OUT/$name.rc)"
  fi
  [ -z "$STOP" ] || return 75
  ttp occupancy $BOX --step test > /dev/null || { echo "chain1840: $name not sent: a stream holds the box"; return 75; }
  $H/fasth3-warm-cover $BOX > /dev/null || { echo "chain1840: $name not sent: fasth3-warm-cover says no"; return 75; }
  t0=$(date +%s)
  echo "chain1840: $name sent ($(TZ=America/Los_Angeles date '+%H:%M:%S PST'))"
  setsid ttp lock --timeout 900 $BOX -- ssh -n -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30 \
    -o ServerAliveCountMax=4 $BOX "[ -e $T/READY ] && [ ! -e $T/HOLD ] || exit 75; awk '{exit !(\$1 < 44)}' /proc/loadavg || { echo \"T1840 not started: host load \$(cut -d' ' -f1 /proc/loadavg) is 44 or more\"; exit 75; }; $cmd" \
    > $OUT/$name.log.run 2>&1 < /dev/null &
  jp=$!
  while :; do wait $jp; rc=$?; kill -0 $jp 2> /dev/null || break; done   # a trapped signal ends `wait` early: wait again
  s=$(grep -ao 'after [0-9]* s' $OUT/$name.log.run | awk '{s += $2} END {print s + 0}')
  echo "chain1840: $name rc $rc, $s s on the device, $(($(date +%s) - t0)) s with the lock wait ($(TZ=America/Los_Angeles date '+%H:%M:%S PST'))"
  [ "$s" -gt 0 ] && $H/fasth3-box-hours add $BOX 1840 "$s" "flash skip-max picture rows: job $name" > /dev/null
  if [ $rc = 75 ] || [ $rc = 255 ]; then   # busy, lane closed, or ssh down: no .rc file, the log is kept aside
    mv -f $OUT/$name.log.run $OUT/$name.log.rc$rc.$t0; return 75
  fi
  mv -f $OUT/$name.log.run $OUT/$name.log
  echo $rc > $OUT/$name.rc
  return $rc
}

one() { # <tag> <budget> <label> <plan> <env file suffix>
  echo "$Q/job1840.sh flash $1 $2 $3 $4 $E$5.env flash"
}
ab() { # <n>: both arms in one hold
  echo "$(one t1840p$1 280 t1840p-served $PLAN -pack2); ra=\$?; $(one t1840b$1 280 t1840b-served $PLAN -pack8194); rb=\$?; echo T1840 ab rc p=\$ra b=\$rb; [ \$ra = 0 ] && [ \$rb = 0 ] && exit 0; [ \$ra = 0 ] || [ \$ra = 7 ] || exit 6; [ \$rb = 0 ] || [ \$rb = 7 ] || exit 6; exit 7"
}

[ $# -gt 0 ] || set -- p0 b0 ab
rc=0
for j in "$@"; do
  case $j in
    p0) job p0 "$(one t1840p0 570 t1840p0-served $COLD -pack2)"; rc=$?
      [ $rc != 7 ] || { job p0-2 "$(one t1840p0b 570 t1840p0-served $COLD -pack2)"; rc=$?; }
      [ $rc = 0 ] || [ $rc = 75 ] || { echo "chain1840: the twin from the private root does not run (rc $rc): stop"; exit 6; } ;;
    b0) job b0 "$(one t1840b0 570 t1840b0-served $COLD -pack8194)"; rc=$?
      [ $rc != 7 ] || { job b0-2 "$(one t1840b0b 570 t1840b0-served $COLD -pack8194)"; rc=$?; }
      [ $rc = 0 ] || [ $rc = 75 ] || { echo "chain1840: the skip-max arm does not run (rc $rc): stop"; exit 6; } ;;
    ab) job ab "$(ab 1)"; rc=$?
      [ $rc != 7 ] || { job ab-2 "$(ab 2)"; rc=$?; }
      [ $rc != 7 ] || { job ab-3 "$(ab 3)"; rc=$?; } ;;
    *) echo "chain1840: no job $j"; exit 2 ;;
  esac
  [ $rc = 75 ] && { echo "chain1840: stopped at $j: busy or signalled, start the chain again"; exit 75; }
  [ $rc = 0 ] || { echo "chain1840: $j ended rc $rc: stop"; exit $rc; }
done
echo "chain1840: end"
