#!/bin/bash
# t748 chain: ring SDPA single-op profiling arms (run748.sh) on blx06 through its broker, one job per arm, at most 2
# tries each, each followed by the CPU reduction on blx06 (post748.sh). Small results come back to blx04 data/t748.
# Arms: $ARMS (default "lofi2 lofi0 hifi2"). The first arm is also the compile test of the instrumented kernels:
# if it never completes the chain stops (exit 21). Later arms that fail are noted and skipped.
# Exit 0: every arm completed and reduced. 21: the first arm never completed. 22: a later arm or a reduction failed.
# 40: chip drop. It waits on the broker most of its life. Safe to rerun: chain_job adopts recorded jobs.
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd)
P=/home/smarton/fasth3/tt-metal; R=/home/smarton/fasth3/data/t748
source "${CHAINLIB:-$P/tt-project/harness/templates/chain/chainlib.sh}"
N=${CHAIN_NAME:-chain748}
M=$D/$N.done; rm -f "$M"
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=$P/tt-project/t702/blx06-sh.sh; CHAIN_POLL=30
CHAIN_SUBMIT_TRIES=120; CHAIN_SUBMIT_WAIT=90   # refused while another FastH3 job is queued
RES=$D/$N.results
CHIPS0=${CHIPS0:-32}
ARMS=${ARMS:-lofi2 lofi0 hifi2}
trap 'echo $? > "$M"' EXIT
cd $P
note() { echo "$(TZ=America/Los_Angeles date '+%F %T %Z') $*" | tee -a $RES; }
chips() { $CHAIN_SSH 'ls /dev/tenstorrent | grep -c "^[0-9][0-9]*$"' 2>/dev/null | tr -dc 0-9; }
boot() { $CHAIN_SSH 'cat /proc/sys/kernel/random/boot_id' 2>/dev/null | tr -dc 'a-f0-9-'; }
fetch() { # one folder's small results back to blx04 (the raw profiler CSV stays on blx06)
  mkdir -p $R/$1
  rsync -a --delete --max-size=20m --exclude=home --exclude='*.csv' -e "ssh -o BatchMode=yes -o ConnectTimeout=20" \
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
    ttp note "t748: device work stopped: blx06 shows $n chips (expected $CHIPS0) after my broker job $CHAIN_JOB_ID ($key)" >/dev/null 2>&1 || true
    exit 40
  fi
  [ $ok = yes ]
}
n=$(chips); note "start: blx06 chips $n boot $(boot) arms '$ARMS'"
[ "$n" = "$CHIPS0" ] || { note "STOP: blx06 shows $n chips before any job of mine"; exit 40; }
first=yes; bad=0
for a in $ARMS; do
  if job $a.1 $a || job $a.2 $a; then
    $CHAIN_SSH "bash $D/post748.sh $a" > $D/post748.$a.log 2>&1; rc=$?
    fetch out_$a
    [ $rc = 0 ] || { note "$a: reduction rc $rc: $(tail -1 $D/post748.$a.log | cut -c1-200)"; bad=1; }
    grep -h "^SUMMARY" $R/out_$a/table.txt 2>/dev/null | tee -a $RES
  else
    note "$a never completed: $(tail -3 $R/out_$a/key.txt 2>/dev/null | cut -c1-200 | tr '\n' '|')"
    [ $first = yes ] && exit 21
    bad=1
  fi
  first=no
done
[ $bad = 0 ] || { note "chain finished with a failed arm or reduction"; exit 22; }
note "chain finished: 0"
