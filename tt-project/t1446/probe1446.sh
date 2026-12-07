#!/bin/bash
# task 1446: the wait probe (read-only, under a minute, run from /home/smarton/fasth3/tt-metal).
# Exit 0 with one line that names what is ready or broken; exit 1 with one constant line while nothing new is.
# What a run has handled is listed by that run, one key a line, in /home/smarton/fasth3/data/t1446/pieces.seen
# (keys: ref-s<S>, pair-s<S>, fail-<job>, fail-pairs1446, fail-pair-s<S>, noise-s<S>, stall-s<S>, pairs-ended, late,
# hitch-<tag>, end-gotrack-<box>, twinS-s42, twinO-s42, late-track). The probe never writes.
#   wakes: a watcher or pairs1446 that failed, or a watcher that ended without its post step's DONE; a start-noise
#   record of a twin that differs; the references' own reads (all three, or 30 min after the first); the pairs
#   (all three with their VBench rows scored, or 60 min after the first pair and 90 min after the last for the scoring).
R=/home/smarton/fasth3/tt-metal; T=$R/tt-project; TTP=$T/harness/bin/ttp
D=/home/smarton/fasth3/data/t1446; RUN=$T/state/runs/5267; SEEN=$D/pieces.seen
LATE=${LATE:-1796707800}  # 21:30 PST 12-07: after pairs1446's own end; a run then says what is still missing
declare -A BOX=([44]=yyz2-d30u08 [42]=yyz2-c28u02 [43]=yyz2-b20u20) JOB=([44]=beanw-s44 [42]=beanw-s42 [43]=go43)
now=$(date +%s)
seen() { grep -q -x -F -- "$1" "$SEEN" 2> /dev/null; }
mt() { stat -c %Y "$1" 2> /dev/null || echo "$now"; }
wake() { echo "t1446 ready: $*"; exit 0; }
cd "$R" || exit 1

refpend=0; pairopen=0; newref=""; newpair=""; firstref=$now; firstpair=$now; lastpair=0
for S in 44 42 43; do
  j=${JOB[$S]}; b=${BOX[$S]}; P=$D/post-$b-s$S
  timeout 20 "$TTP" detach --check "$RUN/$j.rc" > /dev/null 2>&1; c=$?
  if [ $c = 4 ] || { [ $c = 0 ] && [ ! -f "$P/DONE" ]; }; then
    seen "fail-$j" || wake "the watcher $j of seed $S ended (check rc $c) without $P/DONE: $(tail -c 300 "$D/bean-$b-s$S.log" 2> /dev/null | tr '\n' ' ')"
  fi
  if [ $c = 1 ] && [ ! -f "$P/DONE" ] && [ -f "$D/bean-$b-s$S.state" ] && [ $((now - $(mt "$D/bean-$b-s$S.state"))) -ge 5400 ]; then
    seen "stall-s$S" || wake "the watcher $j of seed $S has not read its box ($b) for 90 min ($(head -c 60 "$D/bean-$b-s$S.state" | tr '\n' ' '))"
  fi
  if [ -f "$D/noise-s$S.cmp" ] && ! grep -q '^equal' "$D/noise-s$S.cmp"; then
    seen "noise-s$S" || wake "the twin's start-noise record of seed $S is not the reference's: $(head -c 300 "$D/noise-s$S.cmp")"
  fi
  if [ -e "$D/pairs-s$S.failed" ]; then
    seen "fail-pair-s$S" || wake "the pair step of seed $S failed: $(head -c 300 "$D/pairs-s$S.failed")"
  elif [ -e "$D/pairs-s$S.done" ]; then
    t=$(mt "$D/pairs-s$S.done"); [ "$t" -gt "$lastpair" ] && lastpair=$t
    seen "pair-s$S" || { newpair="$newpair $S"; [ "$t" -lt "$firstpair" ] && firstpair=$t; }
  else
    pairopen=$((pairopen + 1))
    if [ -e "$D/read-s$S-ref.txt" ]; then
      seen "ref-s$S" || { newref="$newref $S"; t=$(mt "$D/read-s$S-ref.txt"); [ "$t" -lt "$firstref" ] && firstref=$t; }
    elif ! seen "fail-$j"; then
      refpend=$((refpend + 1))
    fi
  fi
done

timeout 20 "$TTP" detach --check "$RUN/pairs1446.rc" > /dev/null 2>&1; pc=$?
[ $pc = 4 ] && ! seen fail-pairs1446 && wake "pairs1446 failed: $(tail -c 300 "$D/pairs1446.log" 2> /dev/null | tr '\n' ' ')"

vbleft=0
if [ -s "$D/vb/list.txt" ]; then
  while read -r f tag dims log; do grep -q '^VB ' "$log" 2> /dev/null || vbleft=$((vbleft + 1)); done < "$D/vb/list.txt"
fi

if [ -n "$newpair" ]; then
  if { [ $pairopen = 0 ] || [ $((now - firstpair)) -ge 3600 ]; } && { [ $vbleft = 0 ] || [ $((now - lastpair)) -ge 5400 ] || [ $pc = 0 ]; }; then
    wake "pair reads of seed(s)$newpair ($D/read-s<seed>.txt; $pairopen seed(s) without a pair, $vbleft VBench rows unscored)${newref:+; reference reads of seed(s)$newref}"
  fi
fi
if [ -n "$newref" ] && [ -z "$newpair" ]; then
  if [ $refpend = 0 ] || [ $((now - firstref)) -ge 1800 ]; then
    wake "the references' own reads of seed(s)$newref ($D/read-s<seed>-ref.txt; $refpend reference(s) still rendering; no twin of task 1445 for them yet)"
  fi
fi
if [ $pc = 0 ] && [ $pairopen -gt 0 ] && ! seen pairs-ended; then
  wake "pairs1446 ended with $pairopen seed(s) without a pair: $(tail -c 200 "$D/pairs1446.log" 2> /dev/null | tr '\n' ' ')"
fi
if [ "$now" -ge "$LATE" ] && ! seen late && { [ $pairopen -gt 0 ] || [ -n "$newpair$newref" ]; }; then
  wake "21:30 PST 12-07 has passed with $pairopen seed(s) without a pair"
fi
# the 124-frame tracking-shot references (bean/gotrack1446.sh, started by run 5303); handled keys go into $SEEN
RUN2=/home/smarton/fasth3/tt-metal/tt-project/state/runs/5303
tk() { grep -qxF "$1" "$SEEN" 2> /dev/null; }
for a in yyz2-c28u02 yyz2-b20u20; do
  tg=; for g in 44-124f-track 44-124f-trackhalf; do [ -e "$D/s$g.started/owner-$a" ] && tg=$g; done
  if [ -n "$tg" ] && [ -e "$D/post-$a-s$tg/DONE" ]; then
    tk "hitch-$tg" || wake "the frame-step rows of the $tg reference are written: $D/post-$a-s$tg/rows.txt"
  elif [ -s "$RUN2/gotrack-$a.rc" ]; then
    tk "end-gotrack-$a" || wake "gotrack-$a ended with code $(head -c 8 "$RUN2/gotrack-$a.rc" | tr -dc 0-9) and no rows (log $D/gotrack-$a.log)"
  fi
done
# task 1445's 4 s twins of the port arms on seed 42 (update of 14:46 PST 12-07): shift and flicker rows beside the reference
for arm in S O; do
  f=$(ls /home/smarton/fasth3/data/t1445/out/*/flash$arm-ex4s-n107-*-s42.mp4 2> /dev/null | head -n 1)
  [ -n "$f" ] && ! tk "twin$arm-s42" && wake "task 1445's 4 s twin of arm $arm on seed 42 exists: $f"
done
LATE2=${LATE2:-1796697000}  # 18:30 PST 12-07: the tracking-shot render was due about 17:05 PST
if [ "$now" -ge "$LATE2" ] && ! tk hitch-44-124f-track && ! tk late-track; then
  wake "18:30 PST 12-07 has passed without the tracking-shot rows ($(head -c 60 "$D/bean-yyz2-c28u02-s44-124f-track.state" 2> /dev/null | tr '\n' ' '); log $D/gotrack-yyz2-c28u02.log)"
fi
echo "t1446: waiting on the 124-frame tracking-shot reference on yyz2-c28u02 (log $D/gotrack-yyz2-c28u02.log) and on task 1445's 4 s twins of arms S and O on seed 42"; exit 1
