#!/bin/bash
# t890 post-processing, detached beside the job chain (ttp detach post890 --idle-ok ...): no device work.
# 1. While the chain runs: once 18 or more score lines (6 clips) wait, they go to exabox CPUs through
#    `fasth3-score --exabox --list` (never to blx04's places then: our own timing jobs run there).
# 2. Once the chain has ended (chain890.done, or the detached chain's rc file): the times table at once, the rest
#    of the scoring through `fasth3-score --list`, and beside it the audio export, the PSNR and look images and the
#    speech check (one fasth3-cpu process at a time); the tables and the sheet are rebuilt after every round.
# Ends with /home/smarton/fasth3/data/t890/post.done ("<rc> <lines left>"). A rerun resumes: every step skips what it has.
G=/home/smarton/fasth3/tt-metal; D=$G/tt-project/t890; R=/home/smarton/fasth3/data/t890
H=$G/tt-project/harness/bin
PY="$G/python_env/bin/python -I"
LIST=$R/vb/list.txt
CHAIN_RC=${CHAIN_RC:-$G/tt-project/state/runs/3257/chain890.rc}  # the detached chain's end, should it die without its marker
EARLY=${EARLY:-18}
mkdir -p $R/vb $R/post
rm -f $R/post.done
say() { echo "[post890] $(TZ=America/Los_Angeles date '+%F %T %Z') $*"; }
tables() {
  $PY $D/vbsum890.py > $R/post/vbsum.txt 2>&1; v=$?
  $PY $D/time890.py > $R/post/time.txt 2>&1; t=$?
  $PY $D/sheet890.py > $R/post/sheet.txt 2>&1; s=$?
}
cpu_steps() {
  $H/fasth3-cpu $PY $D/audio890.py > $R/post/audio.log 2>&1; a=$?
  $H/fasth3-cpu $PY $D/frames890.py > $R/post/frames.log 2>&1; f=$?
  $H/fasth3-cpu $PY $D/speech890.py > $R/post/speech.log 2>&1; p=$?
  echo "audio rc=$a frames rc=$f speech rc=$p" >> $R/post/steps.rc
}
strikes=0; timed=0
while :; do
  ended=0; { [ -e $D/chain890.done ] || [ -e $CHAIN_RC ]; } && ended=1
  if [ $ended = 1 ] && [ $timed = 0 ]; then
    tables; timed=1; say "chain ended: times table rc=$t ($R/post/time.txt)"
    gens=$(grep -c . $R/out/results.jsonl 2>/dev/null)
    ttp progress report result --key timing "t890: the timing jobs ended, ${gens:-0} generations in $R/out/results.jsonl, times table $R/post/time.txt" || true
    ttp obligation progress o93 "t890: the timing jobs ended (chain890.done: $(cat $D/chain890.done 2>/dev/null)); ${gens:-0} generations in $R/out/results.jsonl, times table $R/post/time.txt; scoring and the look sheet run" || true
  fi
  $PY $D/vblist890.py > $LIST.tmp && mv $LIST.tmp $LIST
  n=$(grep -c . $LIST)
  if [ $ended = 1 ] && [ -z "$cpu_pid" ]; then cpu_steps & cpu_pid=$!; fi
  if { [ $ended = 1 ] && [ "$n" -gt 0 ]; } || { [ "$n" -ge $EARLY ] && $H/fasth3-exabox-conn up >/dev/null 2>&1; }; then
    say "scoring $n line(s), chain ended=$ended"
    if [ $ended = 1 ]; then $H/fasth3-score --list $LIST; else $H/fasth3-score --exabox --list $LIST; fi
    rc=$?
    left=$($PY $D/vblist890.py --count)
    if [ "$left" -lt "$n" ]; then strikes=0; else strikes=$((strikes + 1)); fi
    say "score rc=$rc, $left line(s) left, strikes $strikes"
    [ "$left" -lt "$n" ] && { ttp progress report result --key "score-$left" "t890: $((n - left)) score line(s) in, $left left ($R/vb)" || true; }
    [ $ended = 1 ] && tables
    [ $strikes -ge 3 ] && { say "scoring made no progress 3 times in a row: going on without the rest"; break; }
    [ "$left" = "$n" ] && sleep 120
    continue
  fi
  [ $ended = 1 ] && break
  sleep 60
done
if [ -n "$cpu_pid" ]; then wait $cpu_pid; fi
# a rerun after the chain's end: the CPU steps run again here (each skips what it has), then the tables and the sheet
cpu_steps
tables
left=$($PY $D/vblist890.py --count)
say "audio rc=$a frames rc=$f speech rc=$p vbsum rc=$v time rc=$t sheet rc=$s, score lines left $left"
rc=0; [ "$a$f$p$v$t$s" = 000000 ] && [ "$left" = 0 ] || rc=1
echo "$rc $left" > $R/post.done
exit $rc
