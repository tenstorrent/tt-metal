#!/bin/bash
# chain1537.sh: task #1537's two blx04 broker jobs, one after the other; each is one model load with one untimed
# clip and then the hedgehog start-picture clips (ex4s) and the pan start-picture clips (ex2s) of seeds 44 42 43,
# 10 s 1344x768, 4 forwards Euler, one pass. TIMEOUT=600 (never more, user msg #945), preemptable, tree 74d30a3909cd.
#   S  the served low-step file v1t as served (tt-project/t1460/run1460.sh srv)
#   L  the 50-step file v1n + LightX2V x1.0 (tt-project/t1460/runL1460.sh L)
# A job that ends other than 0 for a reason that is not its input (exit 2, 3) or its test (exit 6) is submitted
# again under a new key, at most 3 submits a job: the run scripts keep finished clips and resume.
# State: chain1537.state (chain_job adopts a recorded job after a relaunch). End: chain1537.done holds 0 or the fault.
# Launch: ttp detach chain1537 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1537/chain1537.sh
set -o pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t1537
source $P/harness/templates/chain/chainlib.sh
M=$D/chain1537.done; rm -f $M
CHAIN_STATE=$D/chain1537.state; CHAIN_LOG=$D/chain1537.log; CHAIN_SSH=
FAIL=0; trap 'echo $FAIL > $M' EXIT
say() { echo "$(TZ=America/Toronto date '+%F %H:%M %Z') $*" >> $D/chain1537.results; }
submit() {  # <spec>: the task's submit script; a note the moment the broker has the job
  local out rc=0 id
  out=$($D/blx04-submit.sh "$1" 2>&1) || rc=$?
  printf '%s\n' "$out"
  id=$(printf '%s\n' "$out" | sed -n 's/^job=\([0-9][0-9]*\).*/\1/p' | head -1)
  [ -z "$id" ] || ttp note "task #1537 $KEY: blx04 job $id submitted ($(sed -n 's/^CMD=//p' "$1" | cut -c1-200)), 600 s preemptable" >> $CHAIN_LOG 2>&1 || true
  return $rc
}
ENVF=$P/t636/env636.yaml
PLAN=ex4s-10-f4-eu-s44-w,ex4s-10-f4-eu-s44,ex4s-10-f4-eu-s42,ex4s-10-f4-eu-s43,ex2s-10-f4-eu-s42,ex2s-10-f4-eu-s43,ex2s-10-f4-eu-s44
printf 'ID=t1537-S\nTASK=t1537\nCONFIG=t1537-S\nTIMEOUT=600\nWORKDIR=/home/smarton/fasth3/data/t1460\nENV=%s\nCMD=bash %s/t1460/run1460.sh srv 570 %s\n' \
  $ENVF $P $PLAN > $D/spec-S.txt.tmp && mv $D/spec-S.txt.tmp $D/spec-S.txt || { FAIL=2; exit 2; }
printf 'ID=t1537-L\nTASK=t1537\nCONFIG=t1537-L\nTIMEOUT=600\nWORKDIR=/home/smarton/fasth3/data/t1460\nENV=%s\nCMD=bash %s/t1460/runL1460.sh L 570 %s\n' \
  $ENVF $P $PLAN > $D/spec-L.txt.tmp && mv $D/spec-L.txt.tmp $D/spec-L.txt || { FAIL=2; exit 2; }
for j in L S; do
  done_j=1
  for t in 1 2 3; do
    KEY=$j.$t; CHAIN_JOB_EXIT=; CHAIN_JOB_STATUS=; CHAIN_JOB_ID=
    rc=0; chain_job $KEY submit $D/spec-$j.txt < /dev/null || rc=$?
    say "$KEY job ${CHAIN_JOB_ID:-none} status ${CHAIN_JOB_STATUS:-unknown} exit ${CHAIN_JOB_EXIT:--} (chain_job rc $rc)"
    case $rc in 11 | 14 | 255) FAIL=$rc; say "$KEY: chain stops (11 every submit refused, 14 unknown pending submit, 255 broker not reached)"; exit $rc ;; esac
    case "${CHAIN_JOB_EXIT:-}" in
    0) done_j=0; break ;;
    2 | 3 | 6) say "$KEY: exit ${CHAIN_JOB_EXIT} is the job's own input or test: not submitted again"; break ;;
    esac
  done
  [ $done_j = 0 ] || FAIL=1$j
done
say "chain ends, fault $FAIL"
