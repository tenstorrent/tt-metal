#!/bin/bash
# t731 chain: the ref2v A/B arms hifi2 and lofi on blx06, one job at a time through its broker; an arm that ran out
# of its job's time is submitted again and renders only the clips not yet on disk. Then the CPU post-processing
# there (PSNR/PCC, mp4s, stills, audio check), a fetch to blx04, and VBench with its summary and the reference check
# (vb731.sh, on blx04, niced).
# It waits on the broker most of its life. Safe to rerun from the start: chain_job adopts recorded jobs.
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd)
P=/home/smarton/fasth3/tt-metal; R=/home/smarton/fasth3/data/t731
source "${CHAINLIB:-$P/tt-project/harness/templates/chain/chainlib.sh}"
M=$D/chain731.done; rm -f "$M"
CHAIN_STATE=$D/chain731.state; CHAIN_LOG=$D/chain731.log; CHAIN_SSH=$P/tt-project/t702/blx06-sh.sh; CHAIN_POLL=30
RES=$D/chain731.results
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
  note "$key: blx06 job $CHAIN_JOB_ID ($j) status $CHAIN_JOB_STATUS exit $CHAIN_JOB_EXIT complete=$ok clips=$(ls $R/out_$j/gen_ref2v_*_s*.json 2>/dev/null | wc -l) chips_after=$n boot=$(boot)"
  ttp progress report result --key "t731-$key" "blx06 broker job $CHAIN_JOB_ID ($j): exit $CHAIN_JOB_EXIT, complete=$ok" >/dev/null 2>&1 || true
  if [ "$n" != "$CHIPS0" ]; then
    note "STOP: blx06 shows $n chips (expected $CHIPS0) after $key"
    ttp note "t731: device work stopped: blx06 shows $n chips (expected $CHIPS0) after my broker job $CHAIN_JOB_ID ($key)" >/dev/null 2>&1 || true
    exit 40
  fi
  [ $ok = yes ]
}
arm() { local t; for t in 1 2 3 4 5; do job $1.$t $1 && return 0; done; note "$1 never completed"; return 1; }

note "start: blx06 chips $(chips) boot $(boot)"
arm hifi2 || exit 21
arm lofi || exit 22
note "both arms done; post-processing on blx06 (CPU only)"
$CHAIN_SSH "bash $D/post731.sh" > $D/post731.log 2>&1; rc=$?
fetch cmp 200m
note "post rc=$rc"
bash $D/vb731.sh > $D/vb731.log 2>&1; rv=$?
note "vbench and reference check rc=$rv"
[ $rc = 0 ] || exit 30
[ $rv = 0 ] || exit 31
note "chain finished"
