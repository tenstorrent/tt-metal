#!/bin/bash
# t701 chain: the device jobs on blx06, one at a time through its broker: cold (warms the caches on
# the new arm), base, new; then the per-request comparison and the still frame. It waits on the broker
# most of its life. Relaunch the same script after a reboot: chain_job adopts recorded jobs.
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd)
P=/home/smarton/fasth3/tt-metal; R=/home/smarton/fasth3/data/t701
source "${CHAINLIB:-$P/tt-project/harness/templates/chain/chainlib.sh}"
M=$D/chain701.done; rm -f "$M"
CHAIN_STATE=$D/chain701.state; CHAIN_LOG=$D/chain701.log; CHAIN_SSH=$D/blx06-sh.sh; CHAIN_POLL=30
RES=$D/chain701.results
CHIPS0=${CHIPS0:-32}
trap 'echo $? > "$M"' EXIT
cd $P
note() { echo "$(date '+%F %T %Z') $*" | tee -a $RES; }
chips() { $CHAIN_SSH 'ls /dev/tenstorrent | grep -c "^[0-9][0-9]*$"' 2>/dev/null | tr -dc 0-9; }
fetch() { # one job's small results back to blx04
  mkdir -p $R/out_$1
  rsync -a --delete --max-size=400m --exclude=home -e "ssh -o BatchMode=yes -o ConnectTimeout=20" \
    g14blx06:$R/out_$1/ $R/out_$1/ 2>&1 | tail -2
}
job() { # job <run701 job>: 0 when the job left its complete marker
  local j=$1 n ok=no t
  chain_job $j $D/blx06-submit.sh $j
  [ -n "$CHAIN_JOB_ID" ] || { note "$j: not submitted"; return 1; }
  fetch $j
  [ -e $R/out_$j/complete ] && ok=yes
  for t in 1 2 3; do n=$(chips); [ "$n" = "$CHIPS0" ] && break; sleep 120; done
  note "$j: blx06 job $CHAIN_JOB_ID status $CHAIN_JOB_STATUS exit $CHAIN_JOB_EXIT complete=$ok chips_after=$n"
  ttp progress report result --key "t701-$j" "blx06 broker job $CHAIN_JOB_ID ($j): exit $CHAIN_JOB_EXIT, complete=$ok" >/dev/null 2>&1 || true
  if [ "$n" != "$CHIPS0" ]; then
    note "STOP: blx06 shows $n chips (expected $CHIPS0) after $j"
    ttp note "t701: device work stopped: blx06 shows $n chips (expected $CHIPS0) after my broker job $CHAIN_JOB_ID ($j)" >/dev/null 2>&1 || true
    exit 40
  fi
  [ $ok = yes ]
}
arm() { # arm <name>: run it, once more as <name>2 if it did not complete; DONE names the job that completed
  for DONE in $1 ${1}2; do job $DONE && return 0; done
  return 1
}

arm cold || { note "STOP: the cold job did not complete twice"; exit 41; }
arm base || { note "STOP: the base arm did not complete twice"; exit 42; }
B=$DONE
arm new || { note "STOP: the new arm did not complete twice"; exit 43; }
N=$DONE
python3 $D/compare701.py $R/out_$B $R/out_$N > $D/compare.txt 2>&1; c=$?
[ -e $R/out_$N/a1.mp4 ] && ffmpeg -nostdin -loglevel error -y -ss 3 -i $R/out_$N/a1.mp4 -frames:v 1 $R/out_$N/a1_t3s.png
note "compare rc=$c (0: every request bit-identical across arms): $(tail -1 $D/compare.txt)"
exit $c
