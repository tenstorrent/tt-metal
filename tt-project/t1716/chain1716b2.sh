#!/bin/bash
# Task 1716 chain on blx04's broker, second form (run 6717, 16:35 PST 12-12): job A (the before arm alone, job 591) is
# on record, so this goes on at job B: both arms in one job (2714361fe8e8 against 2e1ce1686eb7), tried every 2 minutes
# until the box takes it (the serving project holds blx04 by its hold file, at latest to 23:54 PST: read only, no
# workaround). B again once if it ran out of time; job C (the after arm alone) only after two two-arm jobs gave no
# whole pair. Then the judge, the ROWS note and CHAIN-END. Each job: preemptable, 600 s, one FastH3 job at a time.
# The plan of an arm: the three judged requests, then the twin and seeds 43, 44 with their twins while time is left
# (message id 5048). Rerunning it adopts a recorded job (chainlib).
# Launch: ttp detach t1716-blx04c --idle-ok "waits on the blx04 broker" -- bash /home/smarton/fasth3/data/t1716/job/chain1716b2.sh
set -o pipefail
D=/home/smarton/fasth3/data/t1716/job; Q=/home/smarton/fasth3/data/t1716; PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
TTP=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp; BLOG=/home/smarton/fasth3/data/box-hours/2026-12-12.tsv
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
CHAIN_STATE=$Q/blx04/chain1716b.state; CHAIN_LOG=$Q/blx04/chain.log; CHAIN_SSH=; CHAIN_BOX=blx04; CHAIN_TASK=1716
CHAIN_SUBMIT_TRIES=${T1716_B_TRIES:-220}; CHAIN_SUBMIT_WAIT=120; CHAIN_PLAN=3
END=$Q/blx04/CHAIN-END; rm -f $END
say() { echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') $*" | tee -a $Q/blx04/chain.log; }
have() { [ "$(grep -c '"frames_sha256": "' $Q/out/$1/results.jsonl 2>/dev/null)" -ge 3 ] 2>/dev/null && ! grep -q '"event": "clip_failed"' $Q/out/$1/results.jsonl; }
finish() {  # <before label> <after label> <how the pair ran>
  local line rc
  line=$($PY $D/judge1716.py $1 $2 blx04 2>&1 | tail -1); rc=${PIPESTATUS[0]}
  say "judge rc $rc: $line"
  $TTP note "ROWS /home/smarton/fasth3/data/t1716/DEVICE-ROWS-1716.tsv (blx04, $3): $line" || true
  echo "judge=$rc before=$1 after=$2 how=$3" > $END
  $TTP progress report result --key t1716-pair "pair on blx04 judged, rc $rc: $(echo "$line" | cut -c1-160)" > /dev/null 2>&1 || true
  exit 0
}
( # once, when blx04 has accepted job B: the wait line since 15:56 PST in the box log
  w0=$(TZ=America/Los_Angeles date -d '2026-12-12 15:56' +%s)
  while kill -0 $$ 2> /dev/null; do
    if awk -F'\t' '$1 ~ /^B\./ && $2 == "job" { f = 1 } END { exit !f }' $CHAIN_STATE 2> /dev/null; then
      printf 'WAIT\t15:56 PST\t1716\tblx04\t%s\t%s\n' "$(( ($(date +%s) - w0) / 60 ))" "the serving project held the project host's galaxy (its hold file, its task 10416): job B refused until now; no other box was open (route to f201 down from 16:15 PST)" >> $BLOG
      break
    fi
    sleep 15
  done ) &
have w1-before || { say "no before-arm rows of job 591: chain ends"; echo "judge=none how=before-arm-missing" > $END; exit 1; }
B4=w1-before
chain_job B.1 $D/blx04-submit.sh $D/jobB.spec; R=$?; say "B.1 rc $R job ${CHAIN_JOB_ID:-none} exit ${CHAIN_JOB_EXIT:-none}"
if [ $R = 11 ]; then say "blx04 took no job in $CHAIN_SUBMIT_TRIES tries"; echo "judge=none how=held: blx04 took no job in $CHAIN_SUBMIT_TRIES tries 2 min apart" > $END; exit 75; fi
if have p1-before && have p1-after; then finish p1-before p1-after "both arms in one job, ${CHAIN_JOB_ID:-?}"; fi
chain_job B.2 $D/blx04-submit.sh $D/jobB2.spec; say "B.2 rc $? job ${CHAIN_JOB_ID:-none} exit ${CHAIN_JOB_EXIT:-none}"
if have p2-before && have p2-after; then finish p2-before p2-after "both arms in one job, ${CHAIN_JOB_ID:-?}, the second such job (the first ran out of time)"; fi
chain_job C.1 $D/blx04-submit.sh $D/jobC.spec; say "C.1 rc $? job ${CHAIN_JOB_ID:-none} exit ${CHAIN_JOB_EXIT:-none}"
have p1-before && B4=p1-before; have p2-before && B4=p2-before  # a warm before arm stands closer to job C than the cold one of job A
if have s1-after; then finish $B4 s1-after "an arm a job, back to back: two two-arm jobs ran out of time"; fi
for a in p2-after p1-after; do if have $a; then finish $B4 $a "before arm $B4, after arm $a: no job gave both arms whole"; fi; done
say "no after arm with three rows: chain ends"; echo "judge=none how=after-arm-failed" > $END; exit 1
