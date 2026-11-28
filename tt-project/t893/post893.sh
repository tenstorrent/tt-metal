#!/bin/bash
# t893 post-processing, detached beside the job chain (ttp detach post893 --idle-ok ...): no device work.
# 1. While the chain runs: every clip on disk that lacks a VBench score goes to exabox CPUs through
#    `fasth3-score --exabox --list` (never to blx04's places then: our own timing jobs run there).
# 2. Once the chain has ended (chain.done): the rest through `fasth3-score --list`, and beside it the audio export
#    and measurement and the PSNR and look images (one fasth3-cpu process at a time), then the tables.
# Ends with /home/smarton/fasth3/data/t893/post.done ("<rc> <lines left>"). A rerun resumes: every step skips what it has.
G=/home/smarton/fasth3/tt-metal; D=$G/tt-project/t893; R=/home/smarton/fasth3/data/t893
H=$G/tt-project/harness/bin
PY="$G/python_env/bin/python -I"
LIST=$R/vb/list.txt
CHAIN_RC=${CHAIN_RC:-$G/tt-project/state/runs/3258/chain893b.rc}  # the detached chain's end, should it die without its marker
mkdir -p $R/vb $R/post
rm -f $R/post.done
say() { echo "[post893] $(date -u '+%F %T') UTC $*"; }
strikes=0
while :; do
  ended=0; { [ -e $R/chain.done ] || [ -e $CHAIN_RC ]; } && ended=1
  $PY $D/vblist893.py > $LIST.tmp && mv $LIST.tmp $LIST
  n=$(grep -c . $LIST)
  if [ "$n" -gt 0 ] && { [ $ended = 1 ] || $H/fasth3-exabox-conn up >/dev/null 2>&1; }; then
    if [ $ended = 1 ] && [ -z "$cpu_pid" ]; then
      ( $H/fasth3-cpu $PY $D/audio893.py > $R/post/audio.log 2>&1; echo "audio rc=$?" >> $R/post/steps.rc
        $H/fasth3-cpu $PY $D/frames893.py > $R/post/frames.log 2>&1; echo "frames rc=$?" >> $R/post/steps.rc ) &
      cpu_pid=$!
    fi
    say "scoring $n line(s), chain ended=$ended"
    if [ $ended = 1 ]; then $H/fasth3-score --list $LIST; else $H/fasth3-score --exabox --list $LIST; fi
    rc=$?
    left=$($PY $D/vblist893.py --count)
    if [ "$left" -lt "$n" ]; then strikes=0; else strikes=$((strikes + 1)); fi
    say "score rc=$rc, $left line(s) left, strikes $strikes"
    [ $strikes -ge 3 ] && { say "scoring made no progress 3 times in a row: going on without the rest"; break; }
    [ "$left" = "$n" ] && sleep 120
    continue
  fi
  [ $ended = 1 ] && break
  sleep 60
done
if [ -n "$cpu_pid" ]; then wait $cpu_pid; fi
# a rerun after the chain's end, or a chain that ended with every clip scored: the CPU steps run here (each skips what it has)
$H/fasth3-cpu $PY $D/audio893.py > $R/post/audio.log 2>&1; a=$?
$H/fasth3-cpu $PY $D/frames893.py > $R/post/frames.log 2>&1; f=$?
$PY $D/vbsum893.py > $R/post/vbsum.txt 2>&1; v=$?
$PY $D/time893.py > $R/post/time.txt 2>&1; t=$?
left=$($PY $D/vblist893.py --count)
say "audio rc=$a frames rc=$f vbsum rc=$v time rc=$t, score lines left $left"
rc=0; [ "$a$f$v$t" = 0000 ] && [ "$left" = 0 ] || rc=1
echo "$rc $left" > $R/post.done
exit $rc
