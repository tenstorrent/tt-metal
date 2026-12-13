#!/bin/bash
# t1744, host side: the two pairs, LightX2V then ErosMax, one job per lock hold, the lock released between jobs.
# State: data/t1744/chain.state (finished steps); log: data/t1744/chain.log; last line `CHAIN END <what>`.
# rc 7 (send again: time ran out, or ErosMax's weight cache was built), 75 (busy) and 255 (route) are sent again.
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; D=/home/smarton/fasth3/data/t1744; mkdir -p $D/jobs; touch $D/chain.state
say() { echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') $*" | tee -a $D/chain.log; }
for M in lx eros; do
  grep -qx "$M" $D/chain.state && { say "$M: done before"; continue; }
  n=$(ls $D/jobs 2> /dev/null | grep -c "^$M-[0-9]*\.start$"); tries=0; ok=0; sevens=0
  while [ $tries -lt 12 ]; do
    tries=$((tries + 1)); n=$((n + 1)); TAG=$M-$n
    bash $P/t1744/send1744.sh $TAG 540 $M > $D/jobs/$TAG.send 2>&1; rc=$?
    say "$M job $TAG rc $rc: $(grep -h -E '^(BYTES|job1744 .* end|arm [ab] \(|send1744:)' $D/jobs/$TAG.log 2> /dev/null | tail -n 4 | tr '\n' ';' | cut -c1-420)"
    case $rc in
      0) ok=1; break ;;
      7) sevens=$((sevens + 1)); [ $sevens -le 4 ] || { say "CHAIN END no-progress-$M: 5 jobs in a row asked to be sent again"; exit 1; }; sleep 30 ;;
      75|255) sleep 60 ;;
      *) say "CHAIN END failed-$M rc $rc (job $TAG)"; exit 1 ;;
    esac
  done
  [ $ok = 1 ] || { say "CHAIN END no-finish-$M after $tries jobs"; exit 1; }
  B=$(grep -h '^BYTES' $D/jobs/$TAG.log | tail -n 1)
  case $B in
    "BYTES $M: 6 of 6 "*) echo $M >> $D/chain.state ;;
    *) say "CHAIN END differs-$M: ${B:-no BYTES line}"; exit 1 ;;
  esac
done
say "CHAIN END both-pairs-ran"
