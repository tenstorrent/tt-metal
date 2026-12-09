#!/bin/bash
# t1667 timing chain for f201 (om-f2-gbh01), blx04 side: the stop rule's seconds, one broker job that times a few
# denoise steps of the OLD rung (240,640) and of the NEW rung (212,992) in one process (drive1667.py, arm `timing`).
# Each job is its own broker job (tt-device-mcp run-bg, preemptable, 600 s) under `ttp lock f201`, sent only after
# `ttp occupancy f201 --step test` and the f201 gate (tt-project/t1597/gate1597.sh check: users and Quad first).
# A job that stops on time (the weight leaf was built, or one arm only fitted) is sent again under a new tag.
# Ends with one line: CHAIN1667F DONE ..., CHAIN1667F FAILED: ... or CHAIN1667F HELD: ... (nothing sent, box busy).
# Usage: ttp detach t1667-f201 --idle-ok "waits on the f201 broker" -- bash tt-project/t1667/chain1667f.sh
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; BOX=f201; T=/home/smarton/fasth3-f201
D=/home/smarton/fasth3/data/t1667/f201
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20"
GEN=${T1667_GEN:-a}; ENVF=${T1667_ENV:-t1667.env}; MOST=${T1667_MOST:-6}
say() { echo "$(TZ=America/Toronto date '+%H:%M:%S EST') $*"; }

if [ "${1:-}" = _job ]; then
  # inside the lock: one broker job, submitted and waited for through chainlib (the lock is kept until it has ended)
  shift; tag=$1
  . $P/harness/templates/chain/chainlib.sh
  CHAIN_STATE=$D/chain1667f.state; CHAIN_LOG=$D/chainlib.log; CHAIN_SSH="$SSH $BOX"
  CHAIN_SUBMIT_TRIES=3; CHAIN_SUBMIT_WAIT=60; CHAIN_PLAN=1; CHAIN_LOST_MAX=24
  if [ -z "$(_chain_last "$tag" | cut -f2)" ]; then
    g=$($P/t1597/gate1597.sh check); grc=$?
    echo "GATE $g"
    [ $grc = 0 ] || exit 77
  fi
  chain_job $tag $SSH $BOX "tt-device-mcp run-bg -w $T -t 600 --preemptable '$T/bin/job1667f.sh flash $tag 570 t1667 timing $ENVF'"; crc=$?
  echo "broker job ${CHAIN_JOB_ID:-none}: status ${CHAIN_JOB_STATUS:-?}, exit ${CHAIN_JOB_EXIT:-?}, chain_job rc $crc"
  [ $crc = 255 ] && exit 255
  { [ $crc = 11 ] || [ $crc = 14 ]; } && exit 91
  out=$($SSH $BOX "tt-device-mcp logs $CHAIN_JOB_ID 2>&1 | grep -aE 'job1667f |T1667 |leaf built|CHIPS|Error|Traceback' | tail -n 30 | cut -c1-400; echo RESULT \$(cat $T/jobs/$tag/result 2> /dev/null || echo none)") || exit 255
  echo "$out"
  case $(echo "$out" | grep -a '^RESULT ' | tail -n 1) in
    "RESULT DONE"*) exit 0 ;;
    "RESULT STOPPED"*) exit 7 ;;
    "RESULT REFUSED busy"*) exit 76 ;;
    "RESULT REFUSED chips"*) exit 9 ;;
    "RESULT REFUSED"*) exit 3 ;;
    "RESULT FAILED"*) exit 6 ;;
    *) exit 8 ;;
  esac
fi
mkdir -p $D

job() {  # job <tag>: 0 done, 7 stopped on time, 6/3/8/9/91 failed, 75/76/77 box busy or held (nothing ran), 255 ssh lost
  local tag=$1 rc n=0 g= glast= g0=
  while :; do
    $P/harness/bin/ttp occupancy $BOX --step test > $D/$tag.occ 2>&1; rc=$?
    if [ $rc = 0 ]; then
      if awk -F'\t' -v k="$tag" '$1 == k { f = 1 } END { exit !f }' $D/chain1667f.state 2> /dev/null || g=$($P/t1597/gate1597.sh check); then
        $P/harness/bin/ttp lock --timeout 1500 $BOX -- bash $P/t1667/chain1667f.sh _job $tag > $D/$tag.log 2>&1; rc=$?
      else
        echo "GATE $g" > $D/$tag.log; rc=77
      fi
      if [ $rc = 77 ]; then   # the gate held it (Quad's run, a user job, a queue, the serving worker): nothing was sent
        g=$(grep -a '^GATE ' $D/$tag.log | tail -n 1 | cut -c6-220)
        [ "$g" = "$glast" ] || say "$tag: no job sent: $g; a read every 2 min"
        glast=$g; [ -n "$g0" ] || g0=$(date +%s)
        [ $(($(date +%s) - g0)) -ge ${T1667_GATE_MAX:-10800} ] && break
        sleep 120; continue
      fi
      [ $rc = 75 ] || break
      say "$tag: the box lock is busy (75), try $((n + 1)); again in 1 min"
    else
      say "$tag: occupancy check rc=$rc, no job sent: $(tail -n 1 $D/$tag.occ | cut -c1-160); again in 1 min"; rc=75
    fi
    n=$((n + 1)); [ $n -ge 30 ] && break
    sleep 60
  done
  say "$tag rc=$rc: $(grep -a . $D/$tag.log 2> /dev/null | tail -n 1 | cut -c1-300)"
  return $rc
}

n=0; fails=0
while [ $n -lt $MOST ]; do
  n=$((n + 1)); tag=t1667-tm-$GEN$n
  job $tag; rc=$?
  case $rc in
    0)
      $SSH $BOX "cat $T/out/t1667/timing/done" > $D/done.tmp 2> /dev/null && [ -s $D/done.tmp ] && mv $D/done.tmp $D/done
      $SSH $BOX "cat $T/out/t1667/timing/rows.jsonl" > $D/rows.jsonl.tmp 2> /dev/null && mv $D/rows.jsonl.tmp $D/rows.jsonl
      [ -s $D/done ] || { say "CHAIN1667F FAILED: job $tag says DONE and its done file could not be read"; exit 6; }
      say "CHAIN1667F DONE job $tag: $(cut -c1-600 $D/done)"; exit 0 ;;
    7) say "$tag stopped on time (a leaf build, or one arm only): the job goes again under a new tag" ;;
    75|76|77) say "CHAIN1667F HELD: job $tag was not run, the box is busy or held (rc=$rc)"; exit 75 ;;
    255) fails=$((fails + 1)); [ $fails -ge 3 ] && { say "CHAIN1667F FAILED: ssh to $BOX lost three times"; exit 6; }; sleep 120 ;;
    *) fails=$((fails + 1)); [ $fails -ge 2 ] && { say "CHAIN1667F FAILED: job $tag rc=$rc, second failure: $(grep -a 'RESULT\|Error' $D/$tag.log | tail -n 2 | cut -c1-300 | tr '\n' ' ')"; exit 6; } ;;
  esac
done
say "CHAIN1667F FAILED: $MOST jobs and no done file (each stopped on time)"; exit 6
