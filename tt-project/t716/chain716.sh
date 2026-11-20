#!/bin/bash
# t716 chain: the one A/B device job on blx06 through its broker, then the comparison. It waits on the
# broker most of its life. Relaunch the same script after a reboot: chain_job adopts the recorded job.
# J=ab2 reruns the job under a new key (a preempted or failed first job).
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd)
P=/home/smarton/fasth3/tt-metal; R=/home/smarton/fasth3/data/t701
source "${CHAINLIB:-$P/tt-project/harness/templates/chain/chainlib.sh}"
J=${J:-ab}
M=$D/chain716.done; rm -f "$M"
CHAIN_STATE=$D/chain716.state; CHAIN_LOG=$D/chain716.log; CHAIN_SSH=$P/tt-project/t701/blx06-sh.sh; CHAIN_POLL=30
RES=$D/chain716.results
CHIPS0=${CHIPS0:-32}
trap 'echo $? > "$M"' EXIT
cd $P
note() { echo "$(date '+%F %T %Z') $*" | tee -a $RES; }
chips() { $CHAIN_SSH 'ls /dev/tenstorrent | grep -c "^[0-9][0-9]*$"' 2>/dev/null | tr -dc 0-9; }

chain_job $J $D/blx06-submit.sh $J
[ -n "$CHAIN_JOB_ID" ] || { note "STOP: $J not submitted"; exit 41; }
mkdir -p $R/out_t716_$J
rsync -a --delete --max-size=400m --exclude=home -e "ssh -o BatchMode=yes -o ConnectTimeout=20" \
  g14blx06:$R/out_t716_$J/ $R/out_t716_$J/ 2>&1 | tail -2
ok=no; [ -e $R/out_t716_$J/complete ] && ok=yes
for t in 1 2 3; do n=$(chips); [ "$n" = "$CHIPS0" ] && break; sleep 120; done
tree=$($CHAIN_SSH "cd $P/tt-project/worktrees/t701 && sha256sum -c --quiet $D/arm/orig.sha256 && echo restored" 2>&1 | tail -1)
note "$J: blx06 job $CHAIN_JOB_ID status $CHAIN_JOB_STATUS exit $CHAIN_JOB_EXIT complete=$ok chips_after=$n tree=$tree"
ttp progress report result --key "t716-$J" "blx06 broker job $CHAIN_JOB_ID ($J): exit $CHAIN_JOB_EXIT, complete=$ok" >/dev/null 2>&1 || true
if [ "$n" != "$CHIPS0" ]; then
  note "STOP: blx06 shows $n chips (expected $CHIPS0) after $J"
  ttp note "t716: device work stopped: blx06 shows $n chips (expected $CHIPS0) after my broker job $CHAIN_JOB_ID ($J)" >/dev/null 2>&1 || true
  exit 40
fi
python3 $D/compare716.py $R/out_t716_$J $R/out_base > $D/compare_$J.txt 2>&1; c=$?
note "compare rc=$c (0: bit-identical and past the stop checks; 3: stop; 2: incomplete): $(tail -1 $D/compare_$J.txt)"
[ $ok = yes ] || exit 42
exit $c
