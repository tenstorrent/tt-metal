#!/bin/bash
# chain1722f.sh: task 1722's encoder-only split on f201 (160 W power limit) through its broker (18:56 PST 12-12 update:
# f201 only; the serving project's test hold keeps blx04's galaxy). One job at a time under `ttp lock f201`, behind the
# gate of t1597 and the serving project's warm-cover check (both read right before each submit: no pass, no submit),
# each job preemptable, 600 s at most, with a budget of 300 s of its own (job1722f.sh). Restartable: the box keeps one
# row per finished arm, a later job runs only what is left. Stage A (tags fa.N): the arms that say what the forward is
# made of and the candidate cut (staged, dispatch, nologs, tshard8); stage B (fb.N): what is left (short, traced).
# At most 2 jobs a stage. After each job: the rows from the box, rows-split-1722.md, a ROWS note, the box-hours line.
# Stages the files first when f201/STAGED is missing. Ends with f201/CHAIN-END (one line). Rerunning adopts recorded jobs.
# Launch: ttp detach t1722-f201 --idle-ok "waits on the f201 broker" -- bash /home/smarton/fasth3/data/t1722/job/chain1722f.sh
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; BOX=f201; T=/home/smarton/fasth3-f201; Q=$T/t1722
D=/home/smarton/fasth3/data/t1722; F=$D/f201; O=$D/out/f201-split; ME=$D/job/chain1722f.sh
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20"
say() { echo "chain1722f $(TZ=America/Los_Angeles date '+%H:%M:%S PST'): $*"; }
if [ "${1:-}" = _job ]; then
  shift; tag=$1; arms=$2
  . $P/harness/templates/chain/chainlib.sh
  CHAIN_STATE=$F/chain1722f.state; CHAIN_LOG=$F/chainlib.log; CHAIN_SSH="$SSH $BOX"
  CHAIN_SUBMIT_TRIES=3; CHAIN_SUBMIT_WAIT=60; CHAIN_PLAN=1; CHAIN_LOST_MAX=24
  CHAIN_BOX=f201; CHAIN_TASK=1722
  if [ -z "$(_chain_last "$tag" | cut -f2)" ]; then
    g=$($P/t1597/gate1597.sh check); grc=$?
    echo "GATE $g"
    [ $grc = 0 ] || exit 77
    # the serving project's read-only check, right before the submit (chain_job reads it once more for CHAIN_BOX=f201)
    w=$($P/harness/bin/fasth3-warm-cover $BOX 2>&1 | tail -n 1); wrc=${PIPESTATUS[0]}
    echo "WARMCOVER rc=$wrc $w"
    [ $wrc = 0 ] || { echo "GATE warm-cover check says no (rc $wrc): $w"; exit 77; }
    if [ ! -e $F/SULPHUR-NOTED ]; then
      $P/harness/bin/ttp note --to sulphur "FastH3 task 1722 sends its first job to f201's broker now (tag $tag): the encoder-only timing split of audio-ref cut 4 (the reference soundtrack's encode, no clip, no serving file touched). Up to 4 such jobs tonight, each preemptable, 600 s at most, about 3-5 min, one at a time behind your warm-cover check and the broker; our files are under /home/smarton/fasth3-f201/t1722 only. Nothing to do on your side. [Authored by AI]" > $F/sulphur-note.log 2>&1
      echo "$tag" > $F/SULPHUR-NOTED
    fi
  fi
  chain_job $tag $SSH $BOX "tt-device-mcp run-bg -w $T -t 600 --preemptable '$Q/job1722f.sh $tag 300 $arms'"; crc=$?
  echo "broker job ${CHAIN_JOB_ID:-none}: status ${CHAIN_JOB_STATUS:-?}, exit ${CHAIN_JOB_EXIT:-?}, chain_job rc $crc"
  [ $crc = 255 ] && exit 255
  { [ $crc = 11 ] || [ $crc = 14 ]; } && exit 91
  out=$($SSH $BOX "tt-device-mcp logs $CHAIN_JOB_ID 2>&1 | grep -aE 'job1722f|Error|TT_THROW|TT_FATAL' | tail -n 30 | cut -c1-400; echo RESULT \$(cat $Q/res/$tag 2> /dev/null)" 2>&1)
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
accepted() { awk -F'\t' -v k="$1" '$1 == k && $2 == "job" { f = 1 } END { exit !f }' $F/chain1722f.state 2> /dev/null; }
end() { say "CHAIN1722F $*"; echo "$(TZ=America/Los_Angeles date '+%H:%M PST') $*" > $F/CHAIN-END; }
job() {  # job <tag> <arms>: 0 done, 7 stopped on time, 76 the chips were held, 6/3/8/9/91 failed, 77/75 never sent, 255 ssh lost
  local tag=$1 rc n=0 g= glast= g0=
  while :; do
    $P/harness/bin/ttp occupancy $BOX --step test > $F/$tag.occ 2>&1; rc=$?
    if [ $rc = 0 ]; then
      if accepted $tag || g=$($P/t1597/gate1597.sh check); then
        $P/harness/bin/ttp lock --timeout 1500 $BOX -- bash $ME _job "$@" > $F/$tag.log 2>&1; rc=$?
      else
        echo "GATE $g" > $F/$tag.log; rc=77
      fi
      if [ $rc = 77 ]; then
        g=$(grep -a '^GATE ' $F/$tag.log | tail -n 1 | cut -c6-220)
        [ "$g" = "$glast" ] || say "$tag: no job sent: $g; a read every 2 min"
        glast=$g; [ -n "$g0" ] || g0=$(date +%s)
        [ $(($(date +%s) - g0)) -ge 14400 ] && break
        sleep 120; continue
      fi
      [ $rc = 75 ] || break
      say "$tag: the box lock is busy (75), try $((n + 1)); again in 1 min"
    else
      say "$tag: occupancy check rc=$rc, no job sent: $(tail -n 1 $F/$tag.occ | cut -c1-200); again in 1 min"; rc=75
    fi
    n=$((n + 1)); [ $n -ge 120 ] && break
    sleep 60
  done
  say "$tag rc=$rc: $(grep -a . $F/$tag.log 2> /dev/null | tail -n 1 | cut -c1-300)"
  return $rc
}
after() {  # after <tag> <rc>: the rows from the box, the table, the ROWS note, the box-hours line
  local tag=$1 rc=$2 n s id
  for n in 1 2 3; do
    $SSH $BOX "cat $Q/out/split/results.jsonl 2> /dev/null" > $O/results.jsonl.tmp && break
    sleep 30
  done
  [ -s $O/results.jsonl.tmp ] && mv $O/results.jsonl.tmp $O/results.jsonl
  id=$(grep -ao 'broker job [0-9]*' $F/$tag.log | tail -n 1 | cut -d' ' -f3)
  s=$(grep -ao "end $tag after [0-9]* s" $F/$tag.log | tail -n 1 | cut -d' ' -f4)
  [ -n "$s" ] && $P/harness/bin/fasth3-box-hours add f201 1722 $s "encoder-only split of audio-ref cut 4, job $tag (broker job ${id:-?})" > /dev/null 2>&1
  [ -s $O/results.jsonl ] || return 0
  $PY $D/job/rows1722.py $O > /dev/null 2>&1 || return 0
  {
    echo "Task 1722, encoder-only split of the reference soundtrack's encode. Box f201 (om-f2-gbh01), 160 W power limit;"
    echo "tree 2e1ce1686eb7, build a29b7b89691c, env MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1; rows up to job $tag"
    echo "(broker job ${id:-?}, result rc $rc), $(TZ=America/Los_Angeles date '+%H:%M PST %m-%d'); load1 is the 1-minute host load at each row."
    echo; cat $O/rows.md
  } > $D/rows-split-1722.md
  $P/harness/bin/ttp note "ROWS $D/rows-split-1722.md (task 1722 encoder split on f201 at its 160 W power limit, job $tag, broker job ${id:-?}, rc $rc, load1 $(grep -a . $O/results.jsonl | tail -n 1 | grep -ao '"load1": [0-9.]*' | cut -d' ' -f2)): $(cut -c1-600 $O/rows.short 2> /dev/null)" > /dev/null 2>&1 || true
}
mkdir -p $F $O; rm -f $F/CHAIN-END
if [ ! -e $F/STAGED ]; then
  bash $D/job/stage1722f.sh > $F/stage.log 2>&1 || { end "FAILED staging: $(tail -n 1 $F/stage.log | cut -c1-200)"; exit 6; }
  say "$(tail -n 1 $F/stage.log | cut -c1-200)"
fi
ran=0
for spec in "fa staged,dispatch,nologs,tshard8" "fb staged,dispatch,nologs,short,tshard8,traced"; do
  set -- $spec; st=$1; arms=$2
  for i in 1 2 3 4; do
    job $st.$i $arms; rc=$?
    after $st.$i $rc
    case $rc in
    0) ran=$((ran + 1)); break ;;
    7) ran=$((ran + 1)); [ $i -ge 2 ] && { say "stage $st: arms left after 2 jobs, going on"; break; } ;;
    76) [ $i -ge 4 ] && { end "BUSY the chips were held at 4 jobs of stage $st; rows so far in $D/rows-split-1722.md"; exit 75; }; sleep 120 ;;
    *) end "FAILED job $st.$i rc $rc ($ran jobs ran): $(grep -a . $F/$st.$i.log 2> /dev/null | tail -n 1 | cut -c1-200)"; exit 6 ;;
    esac
  done
done
end "DONE $ran jobs; rows in $D/rows-split-1722.md"
