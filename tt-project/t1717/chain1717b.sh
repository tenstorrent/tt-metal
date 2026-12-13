#!/bin/bash
# chain1717b.sh: task 1717 part B (order o675, step 3 of the 16:45 PST update of 12-12): the LightX2V padding arms on
# f201 through its broker, one model load a job, preemptable, 600 s at most. Pattern of task 1707's chain1707g.sh.
# Arms (drive1717b.py, mode fl, loaded as served): fl our prompt -> 77824; flp served-length prompt -> 79872; flq the
# same request with a rung every 1024 rows -> 78848; tx a text clip -> 73728. A warm clip (w) first per length, then
# seed 42 of every arm, then seeds 43 and 44 while the job has time.
# One try of the route: a lost ssh ends the chain (no ssh loop of ours while the route is down); the wake starts it again.
# Ends with $F/CHAIN-END (one line). Rows: $F/out/pad/results.jsonl; the flp and flq clips: $F/out/pad/clips/.
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; BOX=f201; T=/home/smarton/fasth3-f201; Q=$T/t1717
D=/home/smarton/fasth3/data/t1717; F=$D/padb; S=$D/job
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20"
LABEL=pad
PLAN=${T1717_PLAN:-wfl-s42,wflp-s42,wflq-s42,wtx-s42,fl-s42,flp-s42,flq-s42,tx-s42,fl-s43,flp-s43,flq-s43,fl-s44,flp-s44,flq-s44}
say() { echo "chain1717b $(TZ=America/Los_Angeles date '+%H:%M:%S PST'): $*"; }
mkdir -p $F/out/$LABEL/clips $F/res
if [ "${1:-}" = _job ]; then
  shift; tag=$1
  . $P/harness/templates/chain/chainlib.sh
  CHAIN_STATE=$F/chain1717b.state; CHAIN_LOG=$F/chainlib.log; CHAIN_SSH="$SSH $BOX"
  CHAIN_SUBMIT_TRIES=3; CHAIN_SUBMIT_WAIT=60; CHAIN_PLAN=1; CHAIN_LOST_MAX=24
  CHAIN_BOX=f201; CHAIN_TASK=1717
  if [ -z "$(_chain_last "$tag" | cut -f2)" ]; then
    g=$($P/t1597/gate1597.sh check); grc=$?
    echo "GATE $g"
    [ $grc = 0 ] || exit 77
  fi
  if [ ! -e $F/STAGED ]; then  # four small files (under 100 KB), nothing else: the tree and weights are read in place
    $SSH $BOX "mkdir -p $Q/in && test -e $T/t1707/tree-d9649bb06011/COMMIT && test -e $T/t1707/in/t1663/first.jpg" \
      || { echo "staging: no route, or task 1707's tree or pictures are not on the box"; exit 255; }
    nice -n 19 rsync -a -e "$SSH" $S/job1717b.sh $S/job1717bf.sh $S/drive1717b.py $BOX:$Q/ \
      && nice -n 19 rsync -a -e "$SSH" $S/prompt-long.txt $BOX:$Q/in/ \
      && $SSH $BOX "grep -q '^# READY1717B' $Q/drive1717b.py && test -s $Q/in/prompt-long.txt" || { echo "staging failed"; exit 255; }
    echo "$(TZ=America/Los_Angeles date '+%H:%M PST') job1717b.sh, job1717bf.sh, drive1717b.py, in/prompt-long.txt" > $F/STAGED
  fi
  chain_job $tag $SSH $BOX "tt-device-mcp run-bg -w $T -t 600 --preemptable '$Q/job1717bf.sh $tag 570 $LABEL fl $PLAN build serve'"; crc=$?
  echo "broker job ${CHAIN_JOB_ID:-none}: status ${CHAIN_JOB_STATUS:-?}, exit ${CHAIN_JOB_EXIT:-?}, chain_job rc $crc"
  [ $crc = 255 ] && exit 255
  { [ $crc = 11 ] || [ $crc = 14 ]; } && exit 91
  out=$($SSH $BOX "tt-device-mcp logs $CHAIN_JOB_ID 2>&1 | grep -aE 'job1717b|RESULT1717|T1707 (load|loaded|build|clip|warn|stop|end)|packed sequence|Error|TT_THROW|TT_FATAL' | tail -n 60 | cut -c1-400; echo RESULT \$(cat $Q/res/$tag 2> /dev/null)")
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
  printf 'WAIT\t%s\t1717\tf201\t%s\t%s\n' "$(TZ=America/Los_Angeles date -d @$1 '+%H:%M PST')" "$m" "$2" >> /home/smarton/fasth3/data/box-hours/$(TZ=America/Los_Angeles date +%F).tsv
}
job() {  # job <tag>: 0 done, 7 stopped on time, 6/3/8/9/91 failed, 75/76/77 box busy or held, 255 ssh lost
  local tag=$1 rc n=0 g= glast= g0=
  while :; do
    $P/harness/bin/ttp occupancy $BOX --step test > $F/$tag.occ 2>&1; rc=$?
    if [ $rc = 0 ]; then
      $P/harness/bin/ttp lock --timeout 1500 $BOX -- bash $S/chain1717b.sh _job "$tag" > $F/$tag.log 2>&1; rc=$?
      if [ $rc = 77 ]; then
        g=$(grep -a '^GATE ' $F/$tag.log | tail -n 1 | cut -c6-220)
        [ "$g" = "$glast" ] || say "$tag: no job sent: $g; a read every 2 min"
        glast=$g; [ -n "$g0" ] || g0=$(date +%s)
        [ $(($(date +%s) - g0)) -ge ${T1717_GATE_MAX:-2700} ] && break
        sleep 120; continue
      fi
      [ $rc = 75 ] || break
      [ -n "$g0" ] || g0=$(date +%s); glast="the f201 lock is held by another FastH3 task"
      say "$tag: the box lock is busy (75), try $((n + 1)); again in 1 min"
    else
      say "$tag: occupancy check rc=$rc, no job sent: $(tail -n 1 $F/$tag.occ | cut -c1-200); again in 1 min"; rc=75
      [ -n "$g0" ] || g0=$(date +%s); glast="a live stream holds f201 (occupancy check)"
    fi
    n=$((n + 1)); [ $n -ge 45 ] && break
    sleep 60
  done
  [ -z "$g0" ] || wait_line $g0 "${glast:-f201 busy}"
  say "$tag rc=$rc: $(grep -a . $F/$tag.log 2> /dev/null | tail -n 1 | cut -c1-300)"
  return $rc
}
fetch() {  # the rows, then the timed flp and flq clips (the picture lines' pairs; under 100 MB together)
  $SSH $BOX "cat $Q/out/$LABEL/results.jsonl 2> /dev/null" > $F/out/$LABEL/results.jsonl.tmp \
    && [ -s $F/out/$LABEL/results.jsonl.tmp ] && mv $F/out/$LABEL/results.jsonl.tmp $F/out/$LABEL/results.jsonl
  nice -n 19 rsync -a --max-size=40m -e "$SSH" --include='flp-s*.mp4' --include='flq-s*.mp4' --exclude='*' \
    $BOX:$Q/out/$LABEL/clips/ $F/out/$LABEL/clips/ 2> $F/fetch.err || say "clips: fetch failed: $(head -c 200 $F/fetch.err)"
}
have() {  # have: 0 when the rows hold a timed seed-42 clip of every arm
  python3 - $F/out/$LABEL/results.jsonl <<'PY'
import json, sys
try:
    rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
except OSError:
    sys.exit(1)
got = {r.get("arm") for r in rows if r.get("seed") == 42 and r.get("warm_up") is False and "total_s" in r}
sys.exit(0 if {"fl", "flp", "flq", "tx"} <= got else 1)
PY
}
end() { say "CHAIN1717B $*"; echo "$(TZ=America/Los_Angeles date '+%H:%M PST') $*" > $F/CHAIN-END; }
rm -f $F/CHAIN-END; echo $$ > $F/chain.pid  # the pid probe1717b.sh reads
FAILS=0; i=$(ls $F/res 2> /dev/null | wc -l)
while [ $i -lt ${T1717_MOST:-4} ]; do
  i=$((i + 1)); tag=t1717padj$i
  job $tag; rc=$?
  echo "$(TZ=America/Los_Angeles date '+%H:%M PST') rc=$rc $(grep -a '^RESULT ' $F/$tag.log 2> /dev/null | tail -n 1 | cut -c1-160)" > $F/res/$tag
  case $rc in
  0) fetch; end "DONE with job $tag: the whole plan ran"; exit 0 ;;
  7) fetch; if have; then end "DONE with job $tag: seed 42 of every arm is in the rows, the job's time ended before the whole plan"; exit 0; fi
     say "$tag stopped without seed 42 of every arm (a leaf build or cold kernels): sent again" ;;
  75|76|77) end "HELD at $tag (rc $rc): f201 busy or held"; exit 75 ;;
  255) rm -f $F/res/$tag; end "ROUTE: ssh to f201 lost at $tag; the wake starts the chain again when the route answers"; exit 75 ;;
  *) FAILS=$((FAILS + 1)); fetch
     [ $FAILS -ge 2 ] && { end "FAILED at $tag (rc $rc), second failure: $(grep -aE 'Error|TT_THROW|TT_FATAL|REFUSED|missing' $F/$tag.log | head -n 1 | cut -c1-200)"; exit 6; } ;;
  esac
done
end "FAILED: ${T1717_MOST:-4} jobs sent, seed 42 of every arm is not in the rows"; exit 6
