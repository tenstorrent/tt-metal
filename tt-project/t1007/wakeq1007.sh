#!/bin/bash
# wakeq1007.sh [r4|r|all] [run folder]: t1007's wait on the 15 s rows on the 0.25 Mystic file. Read-only, seconds.
# Exit 0 once a model run has something to judge or repair: the verdict steps (table, background, audio, fast
# VBench: post/<label>.fast.done) of the reference 4-step labels (r4), of the four reference labels (r) or of all
# twelve are done; a label's job failed (the conversion job qconv too); the starter or chain ended other than 0, or
# the post job ended early. 1 while it waits (the starter gives up after 14 h, exit 5, if the file is not whole).
# [run folder] is the post job's (fastq1007, run 3628); the starter (goq1007) stayed in run 3618's.
G=/home/smarton/fasth3/tt-metal; T=$G/tt-project/t1007; P=/home/smarton/fasth3/data/t1007/post
RP=${2:-$G/tt-project/state/runs/3628}; RD=$G/tt-project/state/runs/3618
case "${1:-r4}" in
  r4) want="qr4p qr4l" ;;
  r) want="qr4p qr4l qr8p qr8l" ;;
  *) want="qr4p qr4l qr8p qr8l qt4p qt4l qi4p qi4l qt8p qt8l qi8p qi8l" ;;
esac
n=0; m=0; for l in $want; do m=$((m + 1)); [ ! -e $P/$l.fast.done ] || n=$((n + 1)); done
[ $n -lt $m ] || { echo "t1007: verdict steps of the ${1:-r4} labels done ($n)"; exit 0; }
for f in $T/chain1007q.q*.end; do
  [ ! -s $f ] || [ "$(cat $f)" = 0 ] || { echo "t1007: $(basename $f) says $(cat $f): a label's job failed"; exit 0; }
done
ended() { [ -e $1 ] || $G/tt-project/harness/bin/ttp detach --check $1 > /dev/null 2>&1; }
if ended $RD/goq1007.rc && [ "$(cat $RD/goq1007.rc 2> /dev/null)" != 0 ]; then echo "t1007: starter or chain ended $(cat $RD/goq1007.rc 2> /dev/null || echo 'with no rc')"; exit 0; fi
if ended $RP/fastq1007.rc; then echo "t1007: post job ended with $n of $m labels done"; exit 0; fi
echo "t1007: waiting, $n of $m verdict steps done; $(tail -1 $T/goq1007.status 2> /dev/null | cut -c1-150); $(tail -1 $T/chain1007q.results 2> /dev/null | cut -c1-90)"; exit 1
