#!/bin/bash
# t702 chain: the A/B device jobs on blx06, one at a time through its broker, then the CPU compare there.
# It waits on the broker most of its life. Relaunch the same script after a reboot: chain_job adopts recorded jobs.
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd)
P=/home/smarton/fasth3/tt-metal; R=/home/smarton/fasth3/data/t702
source "${CHAINLIB:-$P/tt-project/harness/templates/chain/chainlib.sh}"
M=$D/chain702.done; rm -f "$M"
CHAIN_STATE=$D/chain702.state; CHAIN_LOG=$D/chain702.log; CHAIN_SSH=$D/blx06-sh.sh; CHAIN_POLL=30
RES=$D/chain702.results
CHIPS0=${CHIPS0:-32}
trap 'echo $? > "$M"' EXIT
cd $P
note() { echo "$(TZ=America/Los_Angeles date '+%F %T %Z') $*" | tee -a $RES; }
chips() { $CHAIN_SSH 'ls /dev/tenstorrent | grep -c "^[0-9][0-9]*$"' 2>/dev/null | tr -dc 0-9; }
boot() { $CHAIN_SSH 'cat /proc/sys/kernel/random/boot_id' 2>/dev/null | tr -dc 'a-f0-9-'; }
fetch() { # one folder's small results back to blx04 (the raw frames stay on blx06)
  mkdir -p $R/$1
  rsync -a --delete --max-size=${2:-20m} --exclude=home --exclude='*.npy' -e "ssh -o BatchMode=yes -o ConnectTimeout=20" \
    g14blx06:$R/$1/ $R/$1/ 2>&1 | tail -2
}
job() { # job <key> <run702 job>: 0 when the job left its complete marker
  local key=$1 j=$2 n ok=no t
  chain_job $key $D/blx06-submit.sh $j
  [ -n "$CHAIN_JOB_ID" ] || { note "$key: not submitted"; return 1; }
  fetch out_$j
  [ -e $R/out_$j/complete ] && ok=yes
  for t in 1 2 3; do n=$(chips); [ "$n" = "$CHIPS0" ] && break; sleep 120; done
  note "$key: blx06 job $CHAIN_JOB_ID ($j) status $CHAIN_JOB_STATUS exit $CHAIN_JOB_EXIT complete=$ok chips_after=$n boot=$(boot)"
  ttp progress report result --key "t702-$key" "blx06 broker job $CHAIN_JOB_ID ($j): exit $CHAIN_JOB_EXIT, complete=$ok" >/dev/null 2>&1 || true
  if [ "$n" != "$CHIPS0" ]; then
    note "STOP: blx06 shows $n chips (expected $CHIPS0) after $key"
    ttp note "t702: device work stopped: blx06 shows $n chips (expected $CHIPS0) after my broker job $CHAIN_JOB_ID ($key)" >/dev/null 2>&1 || true
    exit 40
  fi
  [ $ok = yes ]
}
arm() { local t; for t in 1 2 3; do job $1.$2.$t $1 && return 0; done; note "$1 (round $2) never completed"; return 1; }

for t in 1 2 3 4; do job cold.$t cold && break; [ $t = 4 ] && { note "cold never completed"; exit 20; }; done
# The arms must share one boot of blx06: a reboot between them starts one more round.
for round in 1 2; do
  b0=$(boot); note "round $round: boot $b0"
  arm hifi2 $round || exit 21
  arm lofi $round || exit 22
  arm hifi2x $round || note "hifi2x did not complete: no drift check for round $round"
  b1=$(boot)
  [ -n "$b0" ] && [ "$b0" = "$b1" ] && break
  note "blx06 rebooted during round $round ($b0 -> $b1)"
  [ $round = 2 ] && exit 23
done
note "arms done on boot $b1; comparing on blx06 (CPU only)"
$CHAIN_SSH "bash $D/cmp702.sh" > $D/cmp702.log 2>&1; rc=$?
fetch cmp 200m
note "compare rc=$rc"
[ $rc = 0 ] || exit 30
note "chain finished"
