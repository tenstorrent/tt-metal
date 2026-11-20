#!/bin/bash
# t707 chain: seeds 3 and 4 of both A/B arms on blx06, one job at a time through its broker, then the CPU
# post-processing there (PSNR/PCC, mp4s and stills of the new seeds; audio metrics of seeds 0-4), a fetch to blx04
# and VBench of the clips that are left (vb707.sh, on blx04, niced) with its summary.
# It waits on the broker most of its life. Safe to rerun from the start: chain_job adopts recorded jobs.
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd)
P=/home/smarton/fasth3/tt-metal; R=/home/smarton/fasth3/data/t707
source "${CHAINLIB:-$P/tt-project/harness/templates/chain/chainlib.sh}"
M=$D/chain707.done; rm -f "$M"
CHAIN_STATE=$D/chain707.state; CHAIN_LOG=$D/chain707.log; CHAIN_SSH=$P/tt-project/t702/blx06-sh.sh; CHAIN_POLL=30
RES=$D/chain707.results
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
job() { # job <key> <arm>: 0 when the job left its complete marker
  local key=$1 j=$2 n ok=no t
  chain_job $key $D/blx06-submit.sh $j
  [ -n "$CHAIN_JOB_ID" ] || { note "$key: not submitted"; return 1; }
  fetch out_$j
  [ -e $R/out_$j/complete ] && ok=yes
  for t in 1 2 3; do n=$(chips); [ "$n" = "$CHIPS0" ] && break; sleep 120; done
  note "$key: blx06 job $CHAIN_JOB_ID ($j) status $CHAIN_JOB_STATUS exit $CHAIN_JOB_EXIT complete=$ok chips_after=$n boot=$(boot)"
  ttp progress report result --key "t707-$key" "blx06 broker job $CHAIN_JOB_ID ($j): exit $CHAIN_JOB_EXIT, complete=$ok" >/dev/null 2>&1 || true
  if [ "$n" != "$CHIPS0" ]; then
    note "STOP: blx06 shows $n chips (expected $CHIPS0) after $key"
    ttp note "t707: device work stopped: blx06 shows $n chips (expected $CHIPS0) after my broker job $CHAIN_JOB_ID ($key)" >/dev/null 2>&1 || true
    exit 40
  fi
  [ $ok = yes ]
}
arm() { local t; for t in 1 2 3; do job $1.$t $1 && return 0; done; note "$1 never completed"; return 1; }

note "start: blx06 chips $(chips) boot $(boot)"
arm hifi2 || exit 21
arm lofi || exit 22
note "both arms done; post-processing on blx06 (CPU only)"
$CHAIN_SSH "bash $D/post707.sh" > $D/post707.log 2>&1; rc=$?
fetch cmp 200m
note "post rc=$rc"
T707_SUM=1 bash $D/vb707.sh 0 1 2 3 4 > $D/vb707-final.log 2>&1; rv=$?
note "vbench rc=$rv"
[ $rc = 0 ] || exit 30
[ $rv = 0 ] || exit 31
note "chain finished"
