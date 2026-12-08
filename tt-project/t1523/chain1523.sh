#!/bin/bash
# chain1523.sh: task #1523's two blx04 broker jobs, one after the other; each is one model load with its three
# seeds, TIMEOUT=600 (never more, user msg #945), preemptable, tree 74d30a3909cd.
#   A  2pLs3 on the start-picture request ex4s, seeds 44 42 43 after one untimed clip (tt-project/t1508/run1508.sh)
#   B  L, 4 forwards, on the pan scene ex2, first+last, seeds 44 42 43 (tt-project/t1460/runL1460.sh)
# A job that ends other than 0 for a reason that is not its input (exit 2, 3) or its test (exit 6) is submitted
# again under a new key, at most 3 submits a job: the run scripts keep finished clips and resume.
# State: chain1523.state (chain_job adopts a recorded job after a relaunch). End: chain1523.done holds 0 or the fault.
# Launch: ttp detach chain1523 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1523/chain1523.sh
set -o pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t1523
source $P/harness/templates/chain/chainlib.sh
M=$D/chain1523.done; rm -f $M
CHAIN_STATE=$D/chain1523.state; CHAIN_LOG=$D/chain1523.log; CHAIN_SSH=
FAIL=0; trap 'echo $FAIL > $M' EXIT
say() { echo "$(TZ=America/Toronto date '+%F %H:%M %Z') $*" >> $D/chain1523.results; }
submit() {  # <spec>: the task's submit script; a note the moment the broker has the job
  local out rc=0 id
  out=$($D/blx04-submit.sh "$1" 2>&1) || rc=$?
  printf '%s\n' "$out"
  id=$(printf '%s\n' "$out" | sed -n 's/^job=\([0-9][0-9]*\).*/\1/p' | head -1)
  [ -z "$id" ] || ttp note "task #1523 $KEY: blx04 job $id submitted ($(sed -n 's/^CMD=//p' "$1" | cut -c1-200)), 600 s preemptable" >> $CHAIN_LOG 2>&1 || true
  return $rc
}
ENVF=$P/t636/env636.yaml
PLAN_A=ex4s-10-f4r3-2e-s44-w,ex4s-10-f4r3-2e-s44,ex4s-10-f4r3-2e-s42,ex4s-10-f4r3-2e-s43
PLAN_B=ex2fl-10-f4-eu-s44,ex2fl-10-f4-eu-s42,ex2fl-10-f4-eu-s43
printf 'ID=t1523-A\nTASK=t1523\nCONFIG=t1523-2pLs3\nTIMEOUT=600\nWORKDIR=/home/smarton/fasth3/data/t1508\nENV=%s\nCMD=bash %s/t1508/run1508.sh 2pLs3 570 %s\n' \
  $ENVF $P $PLAN_A > $D/spec-A.txt.tmp && mv $D/spec-A.txt.tmp $D/spec-A.txt || { FAIL=2; exit 2; }
printf 'ID=t1523-B\nTASK=t1523\nCONFIG=t1523-L\nTIMEOUT=600\nWORKDIR=/home/smarton/fasth3/data/t1460\nENV=%s\nCMD=bash %s/t1460/runL1460.sh L 570 %s\n' \
  $ENVF $P $PLAN_B > $D/spec-B.txt.tmp && mv $D/spec-B.txt.tmp $D/spec-B.txt || { FAIL=2; exit 2; }
for j in A B; do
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
