#!/bin/bash
# FastH3 task 1777, blx04 side: the calm-host timing job the coordinator added at 11:15 PST 12-13 (inside message id
# 5392 point 1 and the 8.0 s target of message id 3131): the first job's plan again (as served, 3 small + 2 full,
# 2 small + 2 full; a warm-up each, seeds 44, 42, 43; one model load; body 570 s, never more) under label em-c1777,
# sent when the box's 1-minute load is under 20. The first job's seconds were taken at load 50-115.
# Order: (1) the fetch of the first job's packs first (fin/fetch.done: the timing job must not delay the quality
# rows), (2) at most 15 min of waiting for load1 under 20 with the lane lock free (no lock is held while waiting, so
# another task's job that is ready goes first), then the send anyway with the load stated, (3) chain1777.sh,
# (4) latent hashes against the first job (calmsame1777.py) and the seconds table (SECONDS-calm.md).
# Timing only: no quality read of these clips.
#   CALM_END rc: 0 job done and every latent hash equal; 1 a hash differs or a row is missing; else the chain's rc.
set -u
P=/home/smarton/fasth3/tt-metal/tt-project; D=/home/smarton/fasth3/data/stream-2p2
BOX=yyz2-d30u08; LABEL=em-c1777; L=$D/calm; TTP=$P/harness/bin/ttp
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
mkdir -p $L
say() { echo "[calm1777] $(TZ=America/Los_Angeles date '+%F %H:%M:%S PST') $*"; }
# the first job's 12 tokens, in its order (plans1777.txt holds only the as-served and 2 + 2 arms)
PLAN=; for m in f4-eu f3r2-2p f2r2-2p; do for s in s44-w s44 s42 s43; do PLAN=$PLAN${PLAN:+,}ex4fl-10-$m-$s; done; done
i=0
while [ ! -e $D/fin/fetch.done ]; do
  i=$((i + 1)); [ $i -gt 80 ] && { say "CALM_END rc=75 the fetch of the first job's packs is not done after 40 min"; exit 75; }
  sleep 30
done
say "fetch done; waiting for a calm host (load1 under 20, lane lock free), at most 15 min"
t0=$(date +%s); ld=
while :; do
  ld=$(timeout 30 $SSH $BOX "cut -d' ' -f1 /proc/loadavg" 2> /dev/null)
  timeout 30 $TTP lock --probe $BOX > $L/probe.txt 2>&1; pr=$?
  el=$(( $(date +%s) - t0 ))
  echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') load1 ${ld:-?} lock probe rc=$pr after $el s" >> $L/wait.txt
  if [ $pr = 0 ] && [ -n "$ld" ] && awk -v l="$ld" 'BEGIN { exit !(l < 20) }'; then say "calm: load1 $ld, lock free, after $el s"; break; fi
  [ $el -ge 900 ] && { say "not calm after 15 min (load1 ${ld:-?}, lock probe rc=$pr): sending anyway"; break; }
  sleep 60
done
echo "${ld:-?}" > $L/load-before-submit.txt
$P/t1777/chain1777.sh $BOX $LABEL "$PLAN" > $L/chain.log 2>&1; rc=$?
say "chain rc=$rc: $(grep -a CHAIN_END $L/chain.log | tail -n 1 | cut -c1-220)"
[ $rc = 0 ] || { say "CALM_END rc=$rc"; exit $rc; }
python3 $P/t1777/calmsame1777.py > $L/SAME.txt 2>&1; s=$?
python3 $P/t1777/secs1777.py $LABEL > $D/SECONDS-calm.md 2> $L/secs.err || s=1
say "hashes: $(tail -n 1 $L/SAME.txt | cut -c1-120); seconds in $D/SECONDS-calm.md"
say "CALM_END rc=$s"; exit $s
