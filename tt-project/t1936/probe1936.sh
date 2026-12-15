#!/bin/bash
# Task 1936, retry_when of run 7694's hand-off (read only, model-free). Exit 0 once the wait is over: a lane job's
# clips are on the project host (more post-*.ok than $Q/probe.seen says), a blx04 job has ended (more lines in
# chain-steps.log than probe.seen says), one of the three detached drivers has ended (the om-f3-gbh02 lane chain, the
# blx04 chain, the download watcher of yyz2-c21u08), or it is 15:25 PST 12-15 (the chat has first rows at about
# 15:45 PST: a ROWS note is owed before that passes). Exit 1 while not, always with the same line.
# The next run writes what it has read into probe.seen as "<lane clips> <blx04 job ends> <meas.done it has read>".
Q=/home/smarton/fasth3/data/t1936; R=/home/smarton/fasth3/tt-metal/tt-project/state/runs
sf=0; sb=0; sm=0; [ -r $Q/probe.seen ] && read -r sf sb sm < $Q/probe.seen; sf=${sf:-0}; sb=${sb:-0}; sm=${sm:-0}
nf=$(ls $Q/f302/out/*/post-*.ok 2> /dev/null | wc -l); nb=0; [ -r $Q/chain-steps.log ] && nb=$(wc -l < $Q/chain-steps.log)
# the measure watcher (meas1936.sh, t1936-meas) reads new clips by itself and writes the time of each ended batch
# into meas.done: the wake comes with figures. New clips with no batch for 30 minutes wake it as well.
md=0; [ -r $Q/meas.done ] && md=$(cat $Q/meas.done); now=$(date +%s)
[ "$md" -gt "$sm" ] && { echo "t1936: a measure batch has ended (meas.done $md, read so far $sm; lane clips $nf, blx04 job ends $nb)"; exit 0; }
if [ "$nf" -gt "$sf" ] || [ "$nb" -gt "$sb" ]; then
  new=$(ls -t $Q/f302/out/*/post-*.ok $Q/chain-steps.log 2> /dev/null | head -n 1)
  [ -n "$new" ] && [ $(( now - $(stat -c %Y "$new") )) -ge 1800 ] && { echo "t1936: clips are there for 30 minutes with no measure batch"; exit 0; }
fi
for f in $R/7694/t1936-f302i.rc $R/7679/chain1936.rc $R/7694/t1936-get.rc $R/7694/t1936-meas2.rc; do
  [ -e $f ] && ! grep -qxF $f $Q/probe.rcseen 2> /dev/null && { echo "t1936: ${f##*/} is there (rc $(cat $f))"; exit 0; }
done
[ "$(date +%s)" -ge ${T1936_WAKE:-1797377100} ] && { echo "t1936: the set time has passed with no rows: a ROWS note with the real time is owed"; exit 0; }
echo "t1936: waits for a gap between user jobs on om-f3-gbh02 or blx04 (first clips), or for room on yyz2-c21u08's data disk"; exit 1
