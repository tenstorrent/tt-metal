#!/bin/bash
# after1756.sh <run dir>: the mechanical steps after the two device jobs, detached, no model in the loop.
# 1. waits for the man's post step (post1756.sh man) and prints the man's table to $D/table-man.md;
# 2. waits for the chain's end (the woman's post step) and prints the table of both pictures;
# 3. brings the clips of each picture (fetch1756.sh <pic> clips: shared hold of the lane host, about 120 KiB/s);
# 4. scores each picture's clips through fasth3-score --list (never on blx04), one list after the other;
# 5. prints the table again with the VBench rows and ends with `AFTER END`. Lines go to $D/after.log.
D=/home/smarton/fasth3/data/voice-cardfile; W=/home/smarton/fasth3/tt-metal; S=$W/tt-project/t1756; R=${1:?run dir}
say() { echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') $*" | tee -a $D/after.log; }
waitfor() { local n=$1 t=0; shift; while ! "$@" && [ $t -lt $n ]; do sleep 20; t=$((t + 20)); done; "$@"; }
man_done() { grep -q '^POST END man' $R/t1756post-man.log 2>/dev/null || [ -e $R/t1756post-man.rc ]; }
chain_done() { grep -q 'CHAIN END' $R/t1756chain.log $D/chain.log 2>/dev/null || [ -e $R/t1756chain.rc ]; }
table() { python3 $S/table1756.py $D "$@"; }
mkdir -p $D/vbench
waitfor 3000 man_done; say "man post rc $?: $(tail -n 1 $R/t1756post-man.log | cut -c1-120)"
table man > $D/table-man.md 2>&1; say "table man rc $?"
waitfor 3000 chain_done; say "chain rc $?: $(tail -n 1 $R/t1756chain.log | cut -c1-160)"
table man woman --json $D/verdict-rows.json > $D/table-rows.md 2>&1; say "table rows rc $?"
(
  for P in man woman; do
    waitfor 5400 test -e $D/vbench/list-$P.ready || { say "score $P: no list"; continue; }
    $W/tt-project/harness/bin/fasth3-score --list $D/vbench/list-$P.txt > $D/vbench/score-$P.out 2>&1
    say "score $P rc $?: $(ls $D/vbench | grep -c "^$P-.*\.log$") logs, $(cat $D/vbench/$P-*.log 2>/dev/null | grep -c '^VB ') VB rows"
  done
) &
for P in man woman; do
  bash $S/fetch1756.sh $P clips >> $D/after.log 2>&1; say "clips $P rc $?"
  : > $D/vbench/list-$P.txt
  for F in v1t card; do
    for c in $D/out/$P-$F/clips/*.mp4; do
      [ -e "$c" ] || continue; n=$(basename $c .mp4)
      echo "$c t1756-$P-$F-$n imaging_quality,motion_smoothness $D/vbench/$P-$F-$n.log" >> $D/vbench/list-$P.txt
    done
  done
  touch $D/vbench/list-$P.ready; say "list $P: $(wc -l < $D/vbench/list-$P.txt) clips"
done
wait
table man woman --json $D/verdict.json > $D/table-all.md 2>&1; say "table all rc $?"
say "AFTER END"
