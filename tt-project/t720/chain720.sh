#!/bin/bash
# t720 chain (batch #720 + #721): 10Eros H3 arms of run720.sh on blx06 through its broker, one job at a time, at
# most 2 tries each: default (#720's e2e, no fidelity flag), then #721's A/B arms ring, ffup, qkv. Then the CPU
# compare on blx06 (post720.sh). A family that saves at least 0.15 s per clip (cmp/standing.txt) also runs seeds
# 3-4 (<arm>34) for the 5-seed judging, and the compare runs again. Small results come back to blx04 data/t720.
# Exit 0: every arm completed and the compare ran. 21: an arm never completed. 22: the compare failed. 40: chip drop.
# It waits on the broker most of its life. Safe to rerun from the start: chain_job adopts recorded jobs.
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd)
P=/home/smarton/fasth3/tt-metal; R=/home/smarton/fasth3/data/t720
source "${CHAINLIB:-$P/tt-project/harness/templates/chain/chainlib.sh}"
M=$D/chain720.done; rm -f "$M"
CHAIN_STATE=$D/chain720.state; CHAIN_LOG=$D/chain720.log; CHAIN_SSH=$P/tt-project/t702/blx06-sh.sh; CHAIN_POLL=30
CHAIN_SUBMIT_TRIES=120; CHAIN_SUBMIT_WAIT=90   # refused while another FastH3 job is queued
RES=$D/chain720.results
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
  ttp progress report result --key "t720-$key" "blx06 broker job $CHAIN_JOB_ID ($j): exit $CHAIN_JOB_EXIT, complete=$ok" >/dev/null 2>&1 || true
  if [ "$n" != "$CHIPS0" ]; then
    note "STOP: blx06 shows $n chips (expected $CHIPS0) after $key"
    ttp note "t720: device work stopped: blx06 shows $n chips (expected $CHIPS0) after my broker job $CHAIN_JOB_ID ($key)" >/dev/null 2>&1 || true
    exit 40
  fi
  [ $ok = yes ]
}
arm() { job $1.1 $1 || job $1.2 $1 || { note "$1 never completed"; bad=21; }; }
post() { $CHAIN_SSH "bash $D/post720.sh" > $D/post720.log 2>&1 || { note "compare failed: $(tail -1 $D/post720.log | cut -c1-200)"; bad=${bad:-22}; }; fetch cmp; }

bad=
n=$(chips); note "start: blx06 chips $n boot $(boot)"
[ "$n" = "$CHIPS0" ] || { note "STOP: blx06 shows $n chips before any job of mine"; exit 40; }
arm default
[ -z "$bad" ] || exit $bad   # the branch does not run as staged: the other arms would fail the same way
for a in ring ffup qkv; do arm $a; done
post
more=
for a in $(cat $R/cmp/standing.txt 2>/dev/null); do
  case $a in ffup|qkv) note "$a saves at least 0.15 s per clip: seeds 3-4"; arm ${a}34; more=1 ;; esac
done
[ -z "$more" ] || post
sed -n '1,/^clips against/p' $R/cmp/table.txt 2>/dev/null | tee -a $RES
grep -E "^[a-z0-9]+ against .* byte-identical|^ERROR" $R/cmp/table.txt 2>/dev/null | tee -a $RES
note "chain finished: ${bad:-0}"
exit ${bad:-0}
