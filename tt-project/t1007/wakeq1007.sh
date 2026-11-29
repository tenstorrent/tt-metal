#!/bin/bash
# wakeq1007.sh [r|all] [run folder]: t1007's wait on the 15 s rows on the 0.25 Mystic file. Read-only, seconds.
# Exit 0 once a model run has something to judge or repair: the post steps of the four reference labels (or of all
# twelve) are done; a label's job failed (the conversion job qconv too); the starter or chain ended other than 0, or
# the post job ended early; the file is not whole 3 h after the ask to sulphur (the starter tells the coordinator
# after 1 h, model-free). 1 while it waits.
# [run folder] is the starter's (goq1007, run 3612); the post job (postq1007) stayed in run 3603's.
G=/home/smarton/fasth3/tt-metal; T=$G/tt-project/t1007; P=/home/smarton/fasth3/data/t1007/post
RD=${2:-$G/tt-project/state/runs/3612}; RP=$G/tt-project/state/runs/3603
want="qr4p qr4l qr8p qr8l"; [ "${1:-r}" != all ] || want="$want qt4p qt4l qi4p qi4l qt8p qt8l qi8p qi8l"
n=0; m=0; for l in $want; do m=$((m + 1)); [ ! -e $P/$l.done ] || n=$((n + 1)); done
[ $n -lt $m ] || { echo "t1007: post steps of the ${1:-r} labels done ($n)"; exit 0; }
for f in $T/chain1007q.q*.end; do
  [ ! -s $f ] || [ "$(cat $f)" = 0 ] || { echo "t1007: $(basename $f) says $(cat $f): a label's job failed"; exit 0; }
done
ended() { [ -e $1 ] || $G/tt-project/harness/bin/ttp detach --check $1 > /dev/null 2>&1; }
if ended $RD/goq1007.rc && [ "$(cat $RD/goq1007.rc 2> /dev/null)" != 0 ]; then echo "t1007: starter or chain ended $(cat $RD/goq1007.rc 2> /dev/null || echo 'with no rc')"; exit 0; fi
if ended $RP/postq1007.rc; then echo "t1007: post job ended with $n of $m labels done"; exit 0; fi
old() { [ -e $1 ] && [ $(($(date +%s) - $(stat -c %Y $1))) -ge $2 ]; }
if [ ! -s $T/goq.commit ]; then
  ! old $T/goq.asked-file 10800 || [ -s /home/sulphur/models/v1/v1tm025.safetensors ] || { echo "t1007: the 0.25 file is not whole 3 h after the ask"; exit 0; }
fi
echo "t1007: waiting, $n of $m post steps done; $(tail -1 $T/goq1007.status 2> /dev/null | cut -c1-150); $(tail -1 $T/chain1007q.results 2> /dev/null | cut -c1-90)"; exit 1
