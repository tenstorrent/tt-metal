#!/bin/bash
# chain1756.sh: task 1756's two device jobs on yyz2-d30u08 (the man's picture, then the woman's), each at most
# 570 s under the box's lock (released between jobs), from task 1749's chain1749.sh. After each picture its clips
# are fetched (files only). A picture whose job asks to be sent again is sent again once (at most 2 jobs a picture, 4 in all).
# Last line of chain.log: "CHAIN END ran: <steps> failed: <steps>".
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; D=/home/smarton/fasth3/data/voice-cardfile; mkdir -p $D/jobs; touch $D/chain.state
say() { echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') $*" | tee -a $D/chain.log; }
RAN=; BAD=
for K in ${T1756_STEPS:-man woman}; do
  grep -qx "$K" $D/chain.state && { say "$K: done before"; RAN="$RAN $K"; continue; }
  n=$(ls $D/jobs 2> /dev/null | grep -c "^$K-[0-9]*\.start$"); tries=0; ok=0; sevens=0; why=
  while [ $tries -lt 20 ]; do
    tries=$((tries + 1)); n=$((n + 1)); TAG=$K-$n
    bash $P/t1756/send1756.sh $TAG 570 $K > $D/jobs/$TAG.send 2>&1; rc=$?
    say "$K job $TAG rc $rc: $(grep -h -E '^(job1756 .* end|proc [a-z0-9-]* \(|proc [a-z0-9-]*: |send1756:|job1756: )' $D/jobs/$TAG.log 2> /dev/null | tail -n 4 | tr '\n' ';' | cut -c1-460)"
    case $rc in
      0) ok=1; break ;;
      7) sevens=$((sevens + 1)); [ $sevens -le 1 ] || { why="2 jobs asked to be sent again"; break; }; sleep 20 ;;
      75|255) sleep 60 ;;
      *) why="rc $rc (job $TAG)"; break ;;
    esac
  done
  if [ $ok = 1 ]; then echo $K >> $D/chain.state; RAN="$RAN $K"; else BAD="$BAD $K"; say "$K: FAILED, ${why:-no finish after $tries jobs}; going on"; fi
  say "$K fetch: $(bash $P/t1756/fetch1756.sh $K 2>&1 | grep '^fetch1756' | tr '\n' ';' | cut -c1-200)"
  [ $ok = 1 ] && echo $K-fetched >> $D/chain.state
done
say "CHAIN END ran:${RAN:- none} failed:${BAD:- none}"
