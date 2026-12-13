#!/bin/bash
# chain1785.sh [lx hf]: the two cells of task 1785 on yyz2-d30u08, one after the other, each job at most 570 s under
# the box's lock (released between jobs, so a waiting job of another task goes in between), from task 1761's
# chainda1761.sh. Last line of chain.log: "CHAIN1785 END ran: .. failed: ..".
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); D=/home/smarton/fasth3/data/ref-cells-base; mkdir -p $D/jobs; touch $D/chain.state
say() { echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') $*" | tee -a $D/chain.log; }
RAN=; BAD=
for M in ${*:-lx hf}; do
  grep -qx "$M" $D/chain.state && { say "$M: done before"; RAN="$RAN $M"; continue; }
  n=$(ls $D/jobs 2> /dev/null | grep -c "^$M-[0-9]*\.start$"); tries=0; ok=0; sevens=0; why=
  while [ $tries -lt 12 ]; do
    tries=$((tries + 1)); n=$((n + 1)); TAG=$M-$n
    bash $HERE/send1785.sh $TAG 570 $M > $D/jobs/$TAG.send 2>&1; rc=$?
    say "$M job $TAG rc $rc: $(grep -h -E '^(job1785 .* end|proc [a-z0-9-]*: |send1785:|job1785: )' $D/jobs/$TAG.log 2> /dev/null | tail -n 5 | tr '\n' ';' | cut -c1-560)"
    case $rc in
      0) ok=1; break ;;
      7) sevens=$((sevens + 1)); [ $sevens -le 3 ] || { why="4 jobs asked to be sent again"; break; }; sleep 20 ;;
      75|255) sleep 60 ;;
      *) why="rc $rc (job $TAG)"; break ;;
    esac
  done
  if [ $ok = 1 ]; then echo $M >> $D/chain.state; RAN="$RAN $M"; else BAD="$BAD $M"; say "$M: FAILED, ${why:-no finish after $tries jobs}; going on"; fi
done
say "CHAIN1785 END ran:${RAN:- none} failed:${BAD:- none}"
[ -z "$BAD" ]
