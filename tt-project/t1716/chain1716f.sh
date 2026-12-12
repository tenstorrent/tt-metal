#!/bin/bash
# chain1716f.sh: task 1716's device before/after pair on f201 (160 W limit) through its broker, one job at a time, behind
# the gate of t1597 (never sent past a BUSY), each job preemptable and 600 s at most. Head copied from t1707/chain1707f.sh.
# A job p<i> runs both arms in one broker job (job1716f.sh: before = tree 2714361fe8e8, after = tree 2e1ce1686eb7, 280 s
# an arm), each arm one process with the plan a5-s42,a5-s42,a8-s42: a first request, the same again, a new soundtrack.
# The first jobs warm the box (leaf conversion, kernel compiles); the pair that counts is the last job that ends DONE.
# If three jobs with both arms stop on time, each arm gets broker jobs of its own (q<i>b, q<i>a, 570 s), back to back.
# After each job the rows are fetched to $D/out/<tag>-<arm>/results.jsonl. Ends with $F/CHAIN-END (one line).
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; BOX=f201; T=/home/smarton/fasth3-f201; Q=$T/t1716
D=/home/smarton/fasth3/data/t1716; F=$D/f201
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20"
say() { echo "chain1716f $(TZ=America/Los_Angeles date '+%H:%M:%S PST'): $*"; }
if [ "${1:-}" = _job ]; then
  shift; tag=$1; mode=$2; plan=$3
  . $P/harness/templates/chain/chainlib.sh
  CHAIN_STATE=$F/chain1716f.state; CHAIN_LOG=$F/chainlib.log; CHAIN_SSH="$SSH $BOX"
  CHAIN_SUBMIT_TRIES=3; CHAIN_SUBMIT_WAIT=60; CHAIN_PLAN=1; CHAIN_LOST_MAX=24
  CHAIN_BOX=f201; CHAIN_TASK=1716
  if [ -z "$(_chain_last "$tag" | cut -f2)" ]; then
    g=$($P/t1597/gate1597.sh check); grc=$?
    echo "GATE $g"
    [ $grc = 0 ] || exit 77
  fi
  chain_job $tag $SSH $BOX "tt-device-mcp run-bg -w $T -t 600 --preemptable '$Q/job1716f.sh $tag $mode $plan'"; crc=$?
  echo "broker job ${CHAIN_JOB_ID:-none}: status ${CHAIN_JOB_STATUS:-?}, exit ${CHAIN_JOB_EXIT:-?}, chain_job rc $crc"
  [ $crc = 255 ] && exit 255
  { [ $crc = 11 ] || [ $crc = 14 ]; } && exit 91
  out=$($SSH $BOX "tt-device-mcp logs $CHAIN_JOB_ID 2>&1 | grep -aE 'job1716|ARM1716|RESULT1716|T1707 (load|loaded|build|clip|warn|stop|end)|Error|TT_THROW|TT_FATAL' | tail -n 40 | cut -c1-400; echo RESULT \$(cat $Q/res/$tag 2> /dev/null || echo none)") || exit 255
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
wait_line() {  # wait_line <start epoch> <why>: a wait over 5 min for the box goes in the box log
  local m=$(( ($(date +%s) - $1) / 60 ))
  [ $m -ge 5 ] || return 0
  printf 'WAIT\t%s\t1716\tf201\t%s\t%s\n' "$(TZ=America/Los_Angeles date -d @$1 '+%H:%M PST')" "$m" "$2" >> /home/smarton/fasth3/data/box-hours/2026-12-12.tsv
}
job() {  # job <tag> <label> <kind> <plan>: 0 done, 7 stopped on time, 6/3/8/9/91 failed, 75/76/77 box busy or held, 255 ssh lost
  local tag=$1 rc n=0 g= glast= g0=
  while :; do
    $P/harness/bin/ttp occupancy $BOX --step test > $F/$tag.occ 2>&1; rc=$?
    if [ $rc = 0 ]; then
      if awk -F'\t' -v k="$tag" '$1 == k { f = 1 } END { exit !f }' $F/chain1716f.state 2> /dev/null || g=$($P/t1597/gate1597.sh check); then
        $P/harness/bin/ttp lock --timeout 1500 $BOX -- bash $D/chain1716f.sh _job "$@" > $F/$tag.log 2>&1; rc=$?
      else
        echo "GATE $g" > $F/$tag.log; rc=77
      fi
      if [ $rc = 77 ]; then
        g=$(grep -a '^GATE ' $F/$tag.log | tail -n 1 | cut -c6-220)
        [ "$g" = "$glast" ] || say "$tag: no job sent: $g; a read every 2 min"
        glast=$g; [ -n "$g0" ] || g0=$(date +%s)
        # the 14:58 PST update: f201 not free within 15 min -> the next job may go to om-f3-gbh02 or f202 (the wake decides)
        [ $(($(date +%s) - g0)) -ge 900 ] && [ ! -e $F/HELD-15 ] && echo "$(TZ=America/Los_Angeles date '+%H:%M PST') $tag held 15 min: $g" > $F/HELD-15
        [ $(($(date +%s) - g0)) -ge ${T1716_GATE_MAX:-10800} ] && break
        sleep 120; continue
      fi
      [ $rc = 75 ] || break
      [ -n "$g0" ] || g0=$(date +%s); glast="the f201 lock is held by another FastH3 task"
      say "$tag: the box lock is busy (75), try $((n + 1)); again in 1 min"
    else
      say "$tag: occupancy check rc=$rc, no job sent: $(tail -n 1 $F/$tag.occ | cut -c1-200); again in 1 min"; rc=75
      [ -n "$g0" ] || g0=$(date +%s); glast="a live stream holds f201 (occupancy check)"
    fi
    n=$((n + 1)); [ $n -ge 30 ] && break
    sleep 60
  done
  [ -z "$g0" ] || wait_line $g0 "${glast:-f201 busy}"
  say "$tag rc=$rc: $(grep -a . $F/$tag.log 2> /dev/null | tail -n 1 | cut -c1-300)"
  return $rc
}
fetch() {  # fetch <label>: the label's rows from the box
  local label=$1 n
  mkdir -p $D/out/$label
  for n in 1 2 3; do
    $SSH $BOX "cat $Q/out/$label/results.jsonl 2> /dev/null" > $D/out/$label/results.jsonl.tmp && break
    sleep 30
  done
  [ -s $D/out/$label/results.jsonl.tmp ] && mv $D/out/$label/results.jsonl.tmp $D/out/$label/results.jsonl
}
clips() { grep -ac '"total_s"' $D/out/$1/results.jsonl 2> /dev/null || true; }
end() { say "CHAIN1716F $*"; echo "$(TZ=America/Los_Angeles date '+%H:%M PST') $*" > $F/CHAIN-END; }
mkdir -p $F/res $D/out; rm -f $F/CHAIN-END
if [ ! -e $F/STAGED ]; then
  bash $D/stage1716f.sh > $F/stage.log 2>&1 || { end "FAILED staging: $(head -c 200 $F/STAGE-FAILED 2> /dev/null)"; exit 6; }
fi
say "staged: $(cat $F/STAGED)"
PLAN=a5-s42,a5-s42,a8-s42
FAILS=0; LOST=0
run() {  # run <tag> <mode>: one job; sets RC; ends the chain on a held box, a lost route or a second failure
  local tag=$1 mode=$2 arm
  while :; do
    job $tag $mode $PLAN; RC=$?
    echo "$(TZ=America/Los_Angeles date '+%H:%M PST') rc=$RC $(grep -a '^RESULT ' $F/$tag.log 2> /dev/null | tail -n 1 | cut -c1-200)" > $F/res/$tag
    case $mode in both) for arm in before after; do fetch $tag-$arm; done ;; *) fetch $tag-$mode ;; esac
    case $RC in
    0 | 7) return 0 ;;
    75 | 76 | 77) end "HELD at $tag (rc $RC): f201 busy or held; pair so far: ${PAIR:-none}"; exit 75 ;;
    255) LOST=$((LOST + 1)); [ $LOST -ge 4 ] && { end "FAILED: the route to f201 was lost 4 times, last at $tag"; exit 6; }; sleep 120 ;;
    *) FAILS=$((FAILS + 1))
       [ $FAILS -ge 2 ] && { end "FAILED at $tag (rc $RC), second failure: $(grep -aE 'Error|TT_THROW|TT_FATAL|REFUSED|missing' $F/$tag.log | head -n 1 | cut -c1-200); pair so far: ${PAIR:-none}"; exit 6; }
       return 0 ;;
    esac
  done
}
PAIR=; DONES=0; STOPS=0; i=0
while [ $i -lt ${T1716_MOST:-5} ]; do
  i=$((i + 1)); run p$i both
  case $RC in
  0) DONES=$((DONES + 1)); PAIR="p$i-before p$i-after"; say "p$i DONE: $(clips p$i-before) + $(clips p$i-after) clip rows"
     [ $DONES -ge 2 ] && break ;;
  7) STOPS=$((STOPS + 1)); say "p$i STOPPED: $(clips p$i-before) + $(clips p$i-after) clip rows"
     [ $DONES = 0 ] && [ $STOPS -ge 3 ] && break ;;
  esac
done
if [ $DONES -ge 1 ]; then end "DONE: pair $PAIR (one broker job, both arms), $DONES jobs ended DONE of $i sent"; exit 0; fi
# both arms do not fit one job: each arm in jobs of its own, back to back; an arm's first DONE job is its row set
QB=; QA=
for i in 1 2 3; do
  [ -z "$QB" ] && { run q${i}b before; [ $RC = 0 ] && QB=q${i}b-before; }
  [ -z "$QA" ] && { run q${i}a after; [ $RC = 0 ] && QA=q${i}a-after; }
  [ -n "$QB" ] && [ -n "$QA" ] && break
done
PAIR="$QB $QA"
if [ -n "$QB" ] && [ -n "$QA" ]; then end "DONE: pair $PAIR (an arm a broker job, back to back: both arms did not fit 570 s)"; exit 0; fi
end "FAILED: no whole pair; before '${QB:-none}', after '${QA:-none}'; partial rows in $D/out"
exit 6
