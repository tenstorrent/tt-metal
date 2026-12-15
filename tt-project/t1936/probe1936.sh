#!/bin/bash
# Task 1936, retry_when of run 7694's hand-off (read only, model-free). Exit 0 once the wait is over: a lane job's
# clips are on the project host (more post-*.ok than $Q/probe.seen says), a blx04 job has ended (more lines in
# chain-steps.log than probe.seen says), one of the three detached drivers has ended (the om-f3-gbh02 lane chain, the
# blx04 chain, the download watcher of yyz2-c21u08), or it is 15:25 PST 12-15 (the chat has first rows at about
# 15:45 PST: a ROWS note is owed before that passes). Exit 1 while not, always with the same line.
# The next run writes what it has read into probe.seen as "<lane clips> <blx04 job ends>".
Q=/home/smarton/fasth3/data/t1936; R=/home/smarton/fasth3/tt-metal/tt-project/state/runs
sf=0; sb=0; [ -r $Q/probe.seen ] && read -r sf sb < $Q/probe.seen; sf=${sf:-0}; sb=${sb:-0}
nf=$(ls $Q/f302/out/*/post-*.ok 2> /dev/null | wc -l); nb=0; [ -r $Q/chain-steps.log ] && nb=$(wc -l < $Q/chain-steps.log)
[ "$nf" -gt "$sf" ] && { echo "t1936: $nf clips of the om-f3-gbh02 lane are on the project host ($sf read so far)"; exit 0; }
[ "$nb" -gt "$sb" ] && { echo "t1936: a blx04 job of chain1936 has ended ($nb lines in chain-steps.log, $sb read so far)"; exit 0; }
for f in $R/7694/t1936-f302i.rc $R/7679/chain1936.rc $R/7694/t1936-get.rc; do
  [ -e $f ] && ! grep -qxF $f $Q/probe.rcseen 2> /dev/null && { echo "t1936: ${f##*/} is there (rc $(cat $f))"; exit 0; }
done
[ "$(date +%s)" -ge ${T1936_WAKE:-1797377100} ] && { echo "t1936: the set time has passed with no rows: a ROWS note with the real time is owed"; exit 0; }
echo "t1936: waits for a gap between user jobs on om-f3-gbh02 or blx04 (first clips), or for room on yyz2-c21u08's data disk"; exit 1
