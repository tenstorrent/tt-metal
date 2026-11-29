#!/bin/bash
# t1013: a progress entry on orders o174 and o225 every 100 minutes while the device chain and the scoring loop run
# (the wake comes only when both ended).   prog1013.sh <chain rc file> <scoring rc file>
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t1013; R=/home/smarton/fasth3/data/t1013
RC1=${1:?chain rc}; RC2=${2:?scoring rc}
while :; do
  rc=0; $P/harness/bin/ttp detach --check $RC1 $RC2 > /dev/null 2>&1 || rc=$?; [ $rc = 1 ] || break
  sleep 6000
  clips=$({ ls $R/e2e/[atb]/gen_*_s*.json 2>/dev/null || true; } | wc -l)
  scored=$({ ls $R/e2e/[atb]/vb/*.log 2>/dev/null || true; } | wc -l)
  jobs=$(cat $D/chain1013-e2e-[atb].results 2>/dev/null | wc -l)
  ev="t1013 20-seed check: $clips of 104 clips rendered on blx04 in $jobs broker jobs, $scored scored, at $(TZ=America/Los_Angeles date '+%H:%M PST'); records $R/e2e/<part>/gen_*.json, rows $R/e2e/<part>/rows.txt"
  for o in o174 o225; do $P/harness/bin/ttp obligation progress $o "$ev" > /dev/null 2>&1 || true; done
done
