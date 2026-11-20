#!/bin/bash
# t725 chain: one 10Eros H3 e2e (run725.sh cap) on blx06 through its broker, at most 2 tries, then the CPU compare
# on blx06 against #707's hifi2 arm (post725.sh). Small results come back to blx04 data/t725.
# Exit 0: the arm completed and every clip matches. 21: the arm never completed. 22: the compare failed or a clip
# differs. 40: chip drop. The second launch (tries cap.3, cap.4) writes chain725b.* files. It waits on the broker most of its life. Safe to rerun: chain_job adopts recorded jobs.
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd)
P=/home/smarton/fasth3/tt-metal; R=/home/smarton/fasth3/data/t725
source "${CHAINLIB:-$P/tt-project/harness/templates/chain/chainlib.sh}"
M=$D/chain725b.done; rm -f "$M"
CHAIN_STATE=$D/chain725b.state; CHAIN_LOG=$D/chain725b.log; CHAIN_SSH=$P/tt-project/t702/blx06-sh.sh; CHAIN_POLL=30
CHAIN_SUBMIT_TRIES=120; CHAIN_SUBMIT_WAIT=90   # refused while another FastH3 job is queued
RES=$D/chain725b.results
CHIPS0=${CHIPS0:-32}
trap 'echo $? > "$M"' EXIT
cd $P
note() { echo "$(TZ=America/Los_Angeles date '+%F %T %Z') $*" | tee -a $RES; }
chips() { $CHAIN_SSH 'ls /dev/tenstorrent | grep -c "^[0-9][0-9]*$"' 2>/dev/null | tr -dc 0-9; }
boot() { $CHAIN_SSH 'cat /proc/sys/kernel/random/boot_id' 2>/dev/null | tr -dc 'a-f0-9-'; }
fetch() { # one folder's small results back to blx04 (the raw frames stay on blx06)
  mkdir -p $R/$1
  rsync -a --delete --max-size=40m --exclude=home --exclude='*.npy' -e "ssh -o BatchMode=yes -o ConnectTimeout=20" \
    g14blx06:$R/$1/ $R/$1/ 2>&1 | tail -2
}
job() { # job <key> <arm>: 0 when the job left its complete marker
  local key=$1 j=$2 n ok=no t
  chain_job $key $D/blx06-submit.sh $j
  [ -n "$CHAIN_JOB_ID" ] || { note "$key: not submitted"; return 1; }
  fetch out_$j
  [ "$CHAIN_JOB_EXIT" = 0 ] && [ -e $R/out_$j/complete ] && ok=yes
  for t in 1 2 3; do n=$(chips); [ "$n" = "$CHIPS0" ] && break; sleep 120; done
  note "$key: blx06 job $CHAIN_JOB_ID ($j) status $CHAIN_JOB_STATUS exit $CHAIN_JOB_EXIT complete=$ok chips_after=$n boot=$(boot)"
  if [ "$n" != "$CHIPS0" ]; then
    note "STOP: blx06 shows $n chips (expected $CHIPS0) after $key"
    ttp note "t725: device work stopped: blx06 shows $n chips (expected $CHIPS0) after my broker job $CHAIN_JOB_ID ($key)" >/dev/null 2>&1 || true
    exit 40
  fi
  [ $ok = yes ]
}
n=$(chips); note "start: blx06 chips $n boot $(boot)"
[ "$n" = "$CHIPS0" ] || { note "STOP: blx06 shows $n chips before any job of mine"; exit 40; }
job cap.3 cap || job cap.4 cap || { note "cap never completed"; exit 21; }
$CHAIN_SSH "bash $D/post725.sh" > $D/post725.log 2>&1; rc=$?
fetch cmp
cat $R/cmp/table.txt 2>/dev/null | tee -a $RES
[ $rc = 0 ] || { note "compare rc $rc: $(tail -1 $D/post725.log | cut -c1-200)"; exit 22; }
note "chain finished: 0"
