#!/bin/bash
# t744 chain: the landing e2e on blx06 through its broker, one arm per job (run744.sh), then the CPU compare there
# (post744.sh). cold (up to 4 tries) fills the new build's kernel cache; then land (the landing head, no flag) and
# base (the ltx-rt tip it sits on, MINIMAX_H3_SDPA_MM_FIDELITY=lofi) on one boot of blx06, up to 3 tries each and
# one more round after a reboot. On a full pass it writes e2e.verdict "PASS <head> ...", which push744.sh needs.
# Exit 0: both arms completed and all 10 clips are byte-identical. 20: cold never completed. 21/22: land/base never
# completed. 23: blx06 rebooted in both rounds. 30: the compare failed or a clip differs. 40: chip drop.
# It waits on the broker most of its life. Safe to rerun: chain_job adopts recorded jobs.
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd)
P=/home/smarton/fasth3/tt-metal; R=/home/smarton/fasth3/data/t744
source "${CHAINLIB:-$P/tt-project/harness/templates/chain/chainlib.sh}"
M=$D/chain744.done; rm -f "$M"
CHAIN_STATE=$D/chain744.state; CHAIN_LOG=$D/chain744.log; CHAIN_SSH=$P/tt-project/t702/blx06-sh.sh; CHAIN_POLL=30
CHAIN_SUBMIT_TRIES=120; CHAIN_SUBMIT_WAIT=90   # refused while another FastH3 job is queued or a user stream holds the box
RES=$D/chain744.results; V=$D/e2e.verdict
CHIPS0=${CHIPS0:-32}; HEAD_SHA=$(cat $D/COMMIT); JOBS=
trap 'echo $? > "$M"' EXIT
cd $P
note() { echo "$(TZ=America/Los_Angeles date '+%F %T %Z') $*" | tee -a $RES; }
chips() { $CHAIN_SSH 'ls /dev/tenstorrent | grep -c "^[0-9][0-9]*$"' 2>/dev/null | tr -dc 0-9; }
boot() { $CHAIN_SSH 'cat /proc/sys/kernel/random/boot_id' 2>/dev/null | tr -dc 'a-f0-9-'; }
fetch() { # one folder's small results back to blx04 (the raw frames stay on blx06)
  mkdir -p $R/$1
  rsync -a --delete --max-size=${2:-40m} --exclude=home --exclude='*.npy' -e "ssh -o BatchMode=yes -o ConnectTimeout=20" \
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
  ttp progress report result --key "t744-$key" "blx06 broker job $CHAIN_JOB_ID ($j): exit $CHAIN_JOB_EXIT, complete=$ok" >/dev/null 2>&1 || true
  if [ "$n" != "$CHIPS0" ]; then
    note "STOP: blx06 shows $n chips (expected $CHIPS0) after $key"
    ttp note "t744: device work stopped: blx06 shows $n chips (expected $CHIPS0) after my broker job $CHAIN_JOB_ID ($key)" >/dev/null 2>&1 || true
    exit 40
  fi
  [ $ok = yes ] && LAST=$CHAIN_JOB_ID
}
arm() { local t; for t in 1 2 3; do job $1.$2.$t $1 && { JOBS="$JOBS $1 $LAST"; return 0; }; done; note "$1 (round $2) never completed"; return 1; }

n=$(chips); note "start: head $HEAD_SHA, blx06 chips $n boot $(boot)"
[ "$n" = "$CHIPS0" ] || { note "STOP: blx06 shows $n chips before any job of mine"; exit 40; }
for t in 1 2 3 4; do job cold.$t cold && break; [ $t = 4 ] && { note "cold never completed"; exit 20; }; done
# The arms must share one boot of blx06: a reboot between them starts one more round.
for round in 1 2; do
  b0=$(boot); JOBS=; note "round $round: boot $b0"
  arm land $round || exit 21
  arm base $round || exit 22
  b1=$(boot)
  [ -n "$b0" ] && [ "$b0" = "$b1" ] && break
  note "blx06 rebooted during round $round ($b0 -> $b1)"
  [ $round = 2 ] && exit 23
done
note "arms done on boot $b1 (jobs:$JOBS); comparing on blx06 (CPU only)"
bash $D/post744.sh > $D/post744.log 2>&1; rc=$?
fetch cmp 200m
cat $R/cmp/table.txt 2>/dev/null | tee -a $RES
n=$(chips)
if [ $rc = 0 ] && [ "$n" = "$CHIPS0" ] && head -1 $R/cmp/table.txt | grep -q "10 of 10 clips byte-identical"; then
  echo "PASS $HEAD_SHA blx06 broker jobs$JOBS (boot $b1): $(head -1 $R/cmp/table.txt); chips after $n" > $V.new && mv $V.new $V
  note "chain finished: 0, verdict PASS"
  exit 0
fi
echo "FAIL $HEAD_SHA blx06 broker jobs$JOBS: compare rc $rc, chips $n: $(tail -1 $D/post744.log | cut -c1-200)" > $V.new && mv $V.new $V
note "compare rc $rc: $(tail -1 $D/post744.log | cut -c1-200)"
exit 30
