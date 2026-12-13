#!/bin/bash
# chain1717f.sh: task 1717's cut-3 pair on f201 (guest box) through its broker: ONE job holds both arms (job1717f.sh:
# before 2e1ce1686eb7, then after 347da6f53d63, the land head), preemptable, 600 s at most, body 565 s. Each arm loads
# LightX2V ref2v on base H3 as a served worker does (serving's rung every 2048 rows), the after arm binds rungs 77824
# and 79872 through warmup(rungs=...), then the plan: anc, a5 (first request at 79872), a8, a5 again, a65; seed 42,
# 10 s 1344x768, 4 forwards. Fresh labels per job (<tag>-before, <tag>-after): a job that ends on its time (cold
# kernels in the first job) is sent again whole, up to T1717_MOST jobs (3). stage1717f.sh staged the files ($F/STAGED).
# The pair goes to ONE box: every submit runs through pair-submit.sh, which refuses while blx04's chain c4 holds the pair.
# One try of the route: a lost ssh ends the chain (no ssh loop of ours while the route is down); the wake starts it again.
# Ends with $F/CHAIN-END (one line). Rows: $F/out/<tag>/{before,after}/results.jsonl, fetched after every job.
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; BOX=f201; T=/home/smarton/fasth3-f201; Q=$T/t1717
D=/home/smarton/fasth3/data/t1717; F=$D/c3f; S=$D/job
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20"
PLAN=${T1717_PLAN:-anc-s42,a5-s42,a8-s42,a5-s42,a65-s42}
say() { echo "chain1717f $(TZ=America/Los_Angeles date '+%H:%M:%S PST'): $*"; }
mkdir -p $F/out $F/res
if [ "${1:-}" = _job ]; then
  shift; tag=$1
  . $P/harness/templates/chain/chainlib.sh
  CHAIN_STATE=$F/chain1717f.state; CHAIN_LOG=$F/chainlib.log; CHAIN_SSH="$SSH $BOX"
  CHAIN_SUBMIT_TRIES=3; CHAIN_SUBMIT_WAIT=60; CHAIN_PLAN=1; CHAIN_LOST_MAX=24
  CHAIN_BOX=f201; CHAIN_TASK=1717
  if [ "$(_chain_last "$tag" | cut -f2)" != job ]; then  # no job of this tag on the box yet: every check before a submit
    if [ -s $D/pair-c4.sent ] && ! grep -q '^f201 ' $D/pair-c4.sent; then
      echo "GATE the pair is on $(cut -c1-60 $D/pair-c4.sent): no job on f201"; exit 77
    fi
    $SSH $BOX "test -e /etc/ltx-host/deploying"; drc=$?
    [ $drc = 255 ] && exit 255
    [ $drc = 0 ] && { echo "GATE /etc/ltx-host/deploying is present on f201 (the serving project's update): no job"; exit 77; }
    g=$($P/t1597/gate1597.sh check); grc=$?
    echo "GATE $g"
    [ $grc = 0 ] || exit 77
  fi
  [ -s $F/STAGED ] || { echo "not staged: run stage1717f.sh first"; exit 3; }
  chain_job $tag bash $S/pair-submit.sh f201 $SSH $BOX "tt-device-mcp run-bg -w $T -t 600 --preemptable '$Q/job1717f.sh $tag $PLAN build'"; crc=$?
  echo "broker job ${CHAIN_JOB_ID:-none}: status ${CHAIN_JOB_STATUS:-?}, exit ${CHAIN_JOB_EXIT:-?}, chain_job rc $crc"
  [ $crc = 255 ] && exit 255
  [ $crc = 11 ] && { echo "GATE no submit in $CHAIN_SUBMIT_TRIES tries: $(printf "%s" "${CHAIN_OUT_TEXT:-}" | tail -n 1 | cut -c1-200)"; exit 77; }
  [ $crc = 14 ] && exit 91
  out=$($SSH $BOX "tt-device-mcp logs $CHAIN_JOB_ID 2>&1 | grep -aE 'job1717|RESULT1717|T1707 (load|loaded|build|clip|warn|stop|end)|packed sequence|Error|TT_THROW|TT_FATAL' | tail -n 70 | cut -c1-400; echo RESULT \$(cat $Q/res/$tag 2> /dev/null)")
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
      $P/harness/bin/ttp lock --timeout 1500 $BOX -- bash $S/chain1717f.sh _job "$tag" > $F/$tag.log 2>&1; rc=$?
      if [ $rc = 77 ]; then
        g=$(grep -a '^GATE ' $F/$tag.log | tail -n 1 | cut -c6-220)
        [ "$g" = "$glast" ] || say "$tag: no job sent: $g; a read every 2 min"
        glast=$g; [ -n "$g0" ] || g0=$(date +%s)
        [ $(($(date +%s) - g0)) -ge ${T1717_GATE_MAX:-5400} ] && break
        sleep 120; continue
      fi
      [ $rc = 75 ] || break
      [ -n "$g0" ] || g0=$(date +%s); glast="the f201 lock is held by another FastH3 task"
      say "$tag: the box lock is busy (75), try $((n + 1)); again in 1 min"
    else
      say "$tag: occupancy check rc=$rc, no job sent: $(tail -n 1 $F/$tag.occ | cut -c1-200); again in 1 min"; rc=75
      [ -n "$g0" ] || g0=$(date +%s); glast="a live stream holds f201 (occupancy check)"
    fi
    n=$((n + 1)); [ $n -ge 60 ] && break
    sleep 60
  done
  [ -z "$g0" ] || wait_line $g0 "${glast:-f201 busy}"
  say "$tag rc=$rc: $(grep -a . $F/$tag.log 2> /dev/null | tail -n 1 | cut -c1-300)"
  return $rc
}
fetch() {  # fetch <tag>: both arms' rows (a few hundred KB)
  local tag=$1 a
  for a in before after; do
    mkdir -p $F/out/$tag/$a
    $SSH $BOX "cat $Q/out/$tag-$a/results.jsonl 2> /dev/null" > $F/out/$tag/$a/results.jsonl.tmp \
      && [ -s $F/out/$tag/$a/results.jsonl.tmp ] && mv $F/out/$tag/$a/results.jsonl.tmp $F/out/$tag/$a/results.jsonl
  done
  $SSH $BOX "cat $Q/res/$tag 2> /dev/null; nproc; cut -d' ' -f1-3 /proc/loadavg" > $F/out/$tag/box.txt 2> /dev/null
}
have() {  # have <tag>: 0 when both arms hold anc, the first a5, a8 and the second a5 (a65 may be missing)
  python3 - $F/out/$1 <<'PY'
import json, sys
for a in ("before", "after"):
    try:
        rows = [json.loads(l) for l in open(f"{sys.argv[1]}/{a}/results.jsonl") if l.strip()]
    except OSError:
        sys.exit(1)
    arms = [r.get("arm") for r in rows if "total_s" in r]
    if arms[:4] != ["anc", "a5", "a8", "a5"]:
        sys.exit(1)
PY
}
unmark() { if grep -q '^f201 ' $D/pair-c4.sent 2> /dev/null; then rm -f $D/pair-c4.sent; fi; }  # the next try: either box
end() { say "CHAIN1717F $*"; echo "$(TZ=America/Los_Angeles date '+%H:%M PST') $*" > $F/CHAIN-END; }
rm -f $F/CHAIN-END; echo $$ > $F/chain.pid  # the pid probe1717f.sh reads
FAILS=0; i=$(ls $F/res 2> /dev/null | wc -l)
while [ $i -lt ${T1717_MOST:-3} ]; do
  i=$((i + 1)); tag=t1717c3fj$i
  job $tag; rc=$?
  echo "$(TZ=America/Los_Angeles date '+%H:%M PST') rc=$rc $(grep -a '^RESULT ' $F/$tag.log 2> /dev/null | tail -n 1 | cut -c1-160)" > $F/res/$tag
  case $rc in
  0) fetch $tag; end "DONE with job $tag: both arms ran the whole plan"; exit 0 ;;
  7) fetch $tag; if have $tag; then end "DONE with job $tag: both arms hold anc, a5, a8 and a5 again; the job's time ended before the whole plan"; exit 0; fi
     unmark; say "$tag stopped before both arms had their rows (cold kernels): sent again whole, to the box that opens first" ;;
  75|76|77) rm -f $F/res/$tag; end "HELD at $tag (rc $rc): f201 busy or held"; exit 75 ;;
  255) rm -f $F/res/$tag; end "ROUTE: ssh to f201 lost at $tag; the wake starts the chain again when the route answers"; exit 75 ;;
  *) FAILS=$((FAILS + 1)); fetch $tag; unmark
     [ $FAILS -ge 2 ] && { end "FAILED at $tag (rc $rc), second failure: $(grep -aE 'Error|TT_THROW|TT_FATAL|REFUSED|missing' $F/$tag.log | head -n 1 | cut -c1-200)"; exit 6; } ;;
  esac
done
end "FAILED: ${T1717_MOST:-3} jobs sent, no job gave both arms their rows"; exit 6
