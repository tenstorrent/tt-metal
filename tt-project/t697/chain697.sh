#!/bin/bash
# t697 chain: the phase-1 device jobs on blx06, one at a time through its broker. It waits on the broker
# most of its life. Relaunch the same script after a reboot: chain_job adopts recorded jobs.
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd)
P=/home/smarton/fasth3/tt-metal; R=/home/smarton/fasth3/data/t697
source "${CHAINLIB:-$P/tt-project/harness/templates/chain/chainlib.sh}"
M=$D/chain697.done; rm -f "$M"
CHAIN_STATE=$D/chain697.state; CHAIN_LOG=$D/chain697.log; CHAIN_SSH=$D/blx06-sh.sh; CHAIN_POLL=30
RES=$D/chain697.results
CHIPS0=${CHIPS0:-32}
trap 'echo $? > "$M"' EXIT
cd $P
note() { echo "$(date '+%F %T %Z') $*" | tee -a $RES; }
chips() { $CHAIN_SSH 'ls /dev/tenstorrent | grep -c "^[0-9][0-9]*$"' 2>/dev/null | tr -dc 0-9; }
fetch() { # one job's small results back to blx04
  mkdir -p $R/out_$1
  rsync -a --delete --max-size=400m --exclude=home --exclude='*.tracy' -e "ssh -o BatchMode=yes -o ConnectTimeout=20" \
    g14blx06:$R/out_$1/ $R/out_$1/ 2>&1 | tail -2
}
job() { # job <key> <run697 job>: 0 when the job left its complete marker
  local key=$1 j=$2 n ok=no t
  chain_job $key $D/blx06-submit.sh $j
  [ -n "$CHAIN_JOB_ID" ] || { note "$key: not submitted"; return 1; }
  fetch $j
  [ -e $R/out_$j/complete ] && ok=yes
  for t in 1 2 3; do n=$(chips); [ "$n" = "$CHIPS0" ] && break; sleep 120; done
  note "$key: blx06 job $CHAIN_JOB_ID ($j) status $CHAIN_JOB_STATUS exit $CHAIN_JOB_EXIT complete=$ok chips_after=$n"
  ttp progress report result --key "t697-$key" "blx06 broker job $CHAIN_JOB_ID ($j): exit $CHAIN_JOB_EXIT, complete=$ok" >/dev/null 2>&1 || true
  if [ "$n" != "$CHIPS0" ]; then
    note "STOP: blx06 shows $n chips (expected $CHIPS0) after $key"
    ttp note "t697: device work stopped: blx06 shows $n chips (expected $CHIPS0) after my broker job $CHAIN_JOB_ID ($key)" >/dev/null 2>&1 || true
    exit 40
  fi
  [ $ok = yes ]
}

job smoke smoke || true
echo "$(date +%s)" > $D/smoke.done   # the skill report can be written now
for t in 1 2 3; do job cold.$t cold && break; [ $t = 3 ] && { note "cold never completed"; exit 20; }; done
job base base || job base.r2 base || true
if [ -e $R/out_smoke/streaming_ok ]; then
  for t in 1 2 3; do job prof.$t prof && break; done
else
  note "prof skipped: the smoke job's streaming run with CSVs did not pass"
fi
job base8k base8k || true
job base2 base2 || true
if [ -e $R/out_smoke/tracy_ok ] && [ -e $R/out_prof/complete ]; then
  for t in 1 2; do job names.$t names && break; done
else
  note "names skipped: no working Tracy capture in smoke, or prof did not complete"
fi
note "chain finished"
