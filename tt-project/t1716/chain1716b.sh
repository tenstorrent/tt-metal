#!/bin/bash
# Task 1716 chain on blx04's broker (coordinator update 15:25 PST 12-12): the device before/after of the landed cut
# 2e1ce1686eb7 against 2714361fe8e8. Job A: the before arm alone (570 s; it warms the kernel cache and file cache, and
# its rows stand as the before arm of a split pair); sent again once if it ran out of time. Job B: both arms in one job.
# Job C, only if B did not give both arms: the after arm alone, back to back. Then the judge writes the rows file and
# the ROWS note. Each job: preemptable, 600 s, one FastH3 job at a time (the submit script refuses with 75 meanwhile:
# tried again every 2 minutes, the 15:38 PST update). Rerunning it adopts a recorded job (chainlib).
# Launch: ttp detach t1716-blx04 --idle-ok "waits on the blx04 broker" -- bash /home/smarton/fasth3/data/t1716/job/chain1716b.sh
set -o pipefail
D=/home/smarton/fasth3/data/t1716/job; Q=/home/smarton/fasth3/data/t1716; PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
CHAIN_STATE=$Q/blx04/chain1716b.state; CHAIN_LOG=$Q/blx04/chain.log; CHAIN_SSH=; CHAIN_BOX=blx04; CHAIN_TASK=1716
CHAIN_SUBMIT_TRIES=45; CHAIN_SUBMIT_WAIT=120; CHAIN_PLAN=3
END=$Q/blx04/CHAIN-END; rm -f $END
say() { echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') $*" | tee -a $Q/blx04/chain.log; }
have() { [ "$(grep -c '"frames_sha256": "' $Q/out/$1/results.jsonl 2>/dev/null)" -ge 3 ] 2>/dev/null; }
finish() {  # <before label> <after label> <how the pair ran>
  local line rc
  line=$($PY $D/judge1716.py $1 $2 blx04 2>&1 | tail -1); rc=${PIPESTATUS[0]}
  say "judge rc $rc: $line"
  ttp note "ROWS /home/smarton/fasth3/data/t1716/DEVICE-ROWS-1716.tsv ($3): $line" || true
  echo "judge=$rc before=$1 after=$2 how=$3" > $END
  exit 0
}
B4=
chain_job A.1 $D/blx04-submit.sh $D/jobA.spec; say "A.1 rc $? job ${CHAIN_JOB_ID:-none} exit ${CHAIN_JOB_EXIT:-none}"
if have w1-before; then B4=w1-before
elif [ "${CHAIN_JOB_EXIT:-}" = 7 ] || [ "${CHAIN_JOB_EXIT:-}" = 143 ]; then
  chain_job A.2 $D/blx04-submit.sh $D/jobA2.spec; say "A.2 rc $? job ${CHAIN_JOB_ID:-none} exit ${CHAIN_JOB_EXIT:-none}"
  have w2-before && B4=w2-before
fi
[ -n "$B4" ] || { say "the before arm alone gave no three rows: chain ends, read $Q/out/w1-before/run.log"; echo "judge=none how=before-arm-failed" > $END; exit 1; }
chain_job B.1 $D/blx04-submit.sh $D/jobB.spec; say "B.1 rc $? job ${CHAIN_JOB_ID:-none} exit ${CHAIN_JOB_EXIT:-none}"
if have p1-before && have p1-after; then finish p1-before p1-after "both arms in one job, ${CHAIN_JOB_ID:-?}, after a warm-up job"; fi
chain_job C.1 $D/blx04-submit.sh $D/jobC.spec; say "C.1 rc $? job ${CHAIN_JOB_ID:-none} exit ${CHAIN_JOB_EXIT:-none}"
have p1-before && B4=p1-before  # the warm before arm of the two-arm job stands closer to job C than the cold one of job A
if have s1-after; then finish $B4 s1-after "an arm a job, back to back: the two-arm job ran out of time"; fi
if have p1-after; then finish $B4 p1-after "before arm from the warm-up job, after arm from the two-arm job"; fi
say "no after arm with three rows: chain ends"; echo "judge=none how=after-arm-failed" > $END; exit 1
