#!/bin/bash
# go1740.sh <tag>: the swap job on whichever of the two lanes frees first. Each round asks yyz2-c21u08's lock, then
# yyz2-d30u08's, for 150 s each (ttp lock's own wait); 75 = held, try the other. 7 = stopped on time: the same box
# again under a new job name (the clips done stay). Ends after 16 rounds (about 80 minutes) with 75.
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; D=/home/smarton/fasth3/data/t1740/swap; TAG=${1:?tag}; n=0; r7=0
mkdir -p $D/jobs
for round in $(seq 1 16); do
  for BOX in ${T1740_BOXES:-yyz2-c21u08 yyz2-d30u08}; do
    while :; do
      n=$((n + 1)); J=$TAG-$n
      T1740_LOCK_TIMEOUT=150 bash $P/t1740/swap/send1740.sh send $BOX $J 570; rc=$?
      echo "go1740 $(TZ=America/Los_Angeles date '+%H:%M:%S PST'): $BOX $J rc $rc" | tee -a $D/jobs/$TAG.go
      [ $rc = 7 ] || break
      r7=$((r7 + 1)); [ $r7 -le ${T1740_RESENDS:-1} ] || break   # two jobs at most for one plan
    done
    case $rc in 0) echo $BOX > $D/jobs/$TAG.box; exit 0 ;; 75) ;; *) echo $BOX > $D/jobs/$TAG.box; exit $rc ;; esac
  done
done
exit 75
