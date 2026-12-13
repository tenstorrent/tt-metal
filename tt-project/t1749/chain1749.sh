#!/bin/bash
# chain1749.sh: the voice-overhead table's jobs on yyz2-d30u08, one after the other, each at most 570 s under the
# box's lock (released between jobs), from task 1744's chain1744.sh. Steps in order; a step that fails is logged
# and the chain goes on (the cut-4 arm and the card job must not hold the table back).
# Last line of chain.log: "CHAIN END ran: <steps> failed: <steps>".
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; D=/home/smarton/fasth3/data/t1749; mkdir -p $D/jobs; touch $D/chain.state
say() { echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') $*" | tee -a $D/chain.log; }
RAN=; BAD=
for STEP in ${T1749_STEPS:-lx:tip:both lx:srv:both eros:tip:both eros:srv:both lx:cut4:ref eros:cut4:ref card:tip:both}; do
  M=${STEP%%:*}; X=${STEP#*:}; ARM=${X%%:*}; PARTS=${X#*:}; K=$M-$ARM
  grep -qx "$K" $D/chain.state && { say "$K: done before"; RAN="$RAN $K"; continue; }
  n=$(ls $D/jobs 2> /dev/null | grep -c "^$K-[0-9]*\.start$"); tries=0; ok=0; sevens=0; why=
  while [ $tries -lt 24 ]; do
    tries=$((tries + 1)); n=$((n + 1)); TAG=$K-$n
    bash $P/t1749/send1749.sh $TAG 570 $M $ARM $PARTS > $D/jobs/$TAG.send 2>&1; rc=$?
    say "$K job $TAG rc $rc: $(grep -h -E '^(job1749 .* end|proc [a-z0-9-]* \(|proc [a-z0-9-]*: |send1749:|job1749: )' $D/jobs/$TAG.log 2> /dev/null | tail -n 4 | tr '\n' ';' | cut -c1-460)"
    case $rc in
      0) ok=1; break ;;
      7) sevens=$((sevens + 1)); [ $sevens -le 7 ] || { why="8 jobs asked to be sent again"; break; }; sleep 20 ;;
      75|255) sleep 60 ;;
      *) why="rc $rc (job $TAG)"; break ;;
    esac
  done
  if [ $ok = 1 ]; then echo $K >> $D/chain.state; RAN="$RAN $K"; else BAD="$BAD $K"; say "$K: FAILED, ${why:-no finish after $tries jobs}; going on"; fi
done
say "CHAIN END ran:${RAN:- none} failed:${BAD:- none}"
