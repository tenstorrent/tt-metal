#!/bin/bash
# chain1598b4.sh <name> [<tests, default D,B,A,C>]: the stop-path proof of the f202 job body and driver (job1598b4.sh)
# as ONE job of blx04's device broker, preemptable, 600 s at most. blx04 by the coordinator's update of 06:33 EST 12-09:
# its broker is the same software that stops a guest job on f202. No retry: a second job is a new name.
# Launch: ttp detach <name> --idle-ok "waits on the blx04 broker" -- bash tt-project/t1598/chain1598b4.sh <name> <tests>
set -o pipefail
N=${1:?name}; TESTS=${2:-D,B,A,C}
case $N in ''|*[!a-z0-9]*) echo "name: a-z and 0-9"; exit 2 ;; esac
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t1598; Q=/home/smarton/fasth3/data/t1598
# blx04 reason (the coordinator's line, update of 06:33 EST 12-09):
R0="the stop-path proof runs on blx04 by the coordinator update of 06:33 EST 12-09: same broker software as f202, and its body, tree and weights are staged here; one job per name"
export FASTH3_BLX04_REASON="${FASTH3_BLX04_REASON:-$R0}"
source "${CHAINLIB:-$P/harness/templates/chain/chainlib.sh}"
CHAIN_STATE=$Q/$N.state; CHAIN_LOG=$Q/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=40; CHAIN_SUBMIT_WAIT=120; CHAIN_PLAN=1
now() { TZ=America/Toronto date '+%H:%M %Z'; }
say() { echo "$(now) $*" | tee -a $Q/$N.log; }
mkdir -p $Q/b4 || exit 3
spec=$Q/spec-$N.txt
# The broker time limit is 600, the cap; job1598b4.sh gets 550 s as its budget and ends itself 25 s before that.
printf 'ID=stoppath-t1598-%s\nTASK=t1598\nCONFIG=stoppath-%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/job1598b4.sh 550 %s %s\n' \
  $N $N $Q/b4 $P/t636/env636.yaml $D $N "$TESTS" > $spec.tmp && mv $spec.tmp $spec
# A broker update waits on blx04 for an idle broker (tt-buddy note 15413ac5275b818a): give it up to 90 s before the
# submit, unless this chain already has its job (a relaunch adopts it).
if ! grep -q . $Q/$N.state 2> /dev/null; then
  for i in $(seq 0 9); do
    want=$(awk '{print $2}' /opt/tt-device-broker/pending-head 2> /dev/null); have=$(cat /opt/tt-device-broker/installed.sha 2> /dev/null)
    if [ -z "$want" ] || [ "$want" = "$have" ]; then say "broker update: none pending (installed ${have:0:12})"; break; fi
    [ $i = 9 ] && { say "broker update still pending after 90 s (${want:0:12} against ${have:0:12}): submitting"; break; }
    sleep 10
  done
fi
CHAIN_JOB_EXIT=; CHAIN_JOB_STATUS=; CHAIN_JOB_ID=; rc=0
chain_job $N.1 $D/blx04-submit.sh $spec < /dev/null || rc=$?
[ -n "$CHAIN_JOB_ID" ] || { say "$N: no job (rc=$rc): every submit was refused or the broker lost it"; echo "NOJOB rc $rc" > $Q/$N.result; exit 12; }
say "$N blx04 job $CHAIN_JOB_ID ended ${CHAIN_JOB_STATUS:-unknown} exit ${CHAIN_JOB_EXIT:--}"
L=$(ls -t /var/log/tt-device-broker/*_"$CHAIN_JOB_ID".log 2> /dev/null | head -1)
{ echo "JOB $CHAIN_JOB_ID status ${CHAIN_JOB_STATUS:-unknown} exit ${CHAIN_JOB_EXIT:--} log ${L:-none}"
  [ -z "$L" ] || grep -aE 'STOPTEST|STOPRESULT|job1598b4 |SIGTERM|SIGKILL|preempt|reset' "$L" | cut -c1-700 | head -n 80; } > $Q/$N.result.tmp && mv $Q/$N.result.tmp $Q/$N.result
if [ -n "$L" ] && grep -aqE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L"; then say "device fault lines in job $CHAIN_JOB_ID's log"; exit 99; fi
[ "$CHAIN_JOB_EXIT" = 0 ] && { say "$N: chain ends with 0"; exit 0; }
say "$N: chain ends with 6"; exit 6
