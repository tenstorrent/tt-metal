#!/bin/bash
# t893 post-processing, detached beside the job chain (ttp detach post893b --idle-ok ...): no device work.
# Scoring runs on blx04's 4 shared places through `fasth3-score --local --list` (update of 17:50 PST 11-27: no exabox
# node of ours is free tonight), two lines at a time, so the order of vblist893.py (the 10 s Sol cells first) is
# taken again after each pair. Beside it, whenever new clips are on disk: the audio export and measurement and the
# PSNR and look images (one fasth3-cpu process at a time), then the tables and the sheet.
# Markers in /home/smarton/fasth3/data/t893: post10fast.done (the 20 clips of the 10 s Sol cells are on disk, their
# fast dimensions scored, their audio and images made: the first look can be taken), post10.done (all their
# dimensions scored), post.done ("<rc> <lines left>", the end). A rerun resumes: every step skips what it has.
G=/home/smarton/fasth3/tt-metal; D=$G/tt-project/t893; R=/home/smarton/fasth3/data/t893
H=$G/tt-project/harness/bin
PY="$G/python_env/bin/python -I"
LIST=$R/vb/list.txt
CHAIN_RC=${CHAIN_RC:-$G/tt-project/state/runs/3281/chain893c.rc}  # the detached chain's end, should it die without its marker
mkdir -p $R/vb $R/post
rm -f $R/post.done
say() { echo "[post893] $(date -u '+%F %T') UTC $*"; }
tables() {
  $PY $D/vbsum893.py > $R/post/vbsum.txt 2>&1; v=$?
  $PY $D/time893.py > $R/post/time.txt 2>&1; t=$?
  $PY $D/sheet893.py > $R/post/sheet.log 2>&1; h=$?
}
cpu_steps() {
  $H/fasth3-cpu $PY $D/audio893.py > $R/post/audio.log 2>&1; echo "$(date -u '+%F %T') audio rc=$?" >> $R/post/steps.rc
  $H/fasth3-cpu $PY $D/frames893.py > $R/post/frames.log 2>&1; echo "$(date -u '+%F %T') frames rc=$?" >> $R/post/steps.rc
}
strikes=0; cpu_pid=; cpu_seen=-1; cpu_made=-1
while :; do
  ended=0; { [ -e $R/chain.done ] || [ -e $CHAIN_RC ]; } && ended=1
  $PY $D/vblist893.py > $LIST.tmp && mv $LIST.tmp $LIST
  n=$(grep -c . $LIST)
  clips=$($PY -c "import sys; sys.path.insert(0, '$D'); import cells893 as C; print(sum(1 for _ in C.clips()))")
  if [ -n "$cpu_pid" ] && ! kill -0 $cpu_pid 2>/dev/null; then wait $cpu_pid; cpu_pid=; cpu_made=$cpu_seen; tables; fi
  if [ -z "$cpu_pid" ] && [ "$clips" != "$cpu_made" ]; then cpu_steps & cpu_pid=$!; cpu_seen=$clips; fi
  read -r miss fast10 left10 all <<< "$($PY $D/vblist893.py --stage)"
  if [ "$miss" = 0 ] && [ "$cpu_made" = "$clips" ]; then
    if [ "$fast10" = 0 ] && [ ! -e $R/post10fast.done ]; then tables; date -u '+%F %T UTC' > $R/post10fast.done; say "10 s Sol cells: clips, fast dimensions, audio and images are in"; fi
    if [ "$left10" = 0 ] && [ ! -e $R/post10.done ]; then tables; date -u '+%F %T UTC' > $R/post10.done; say "10 s Sol cells: every dimension is scored"; fi
  fi
  if [ "$n" -gt 0 ]; then
    off=$((2 * strikes))  # lines that did not score are stepped over, so one bad clip does not hold the rest
    if [ $off -ge $n ]; then
      [ $ended = 1 ] && { say "no line left that scores: going on without the rest"; break; }
      strikes=0; off=0; sleep 300
    fi
    tail -n +$((off + 1)) $LIST | head -n 2 > $LIST.now
    say "scoring $(awk '{printf "%s:%s ", $2, $3}' $LIST.now)($n line(s) left, chain ended=$ended)"
    $H/fasth3-score --local --list $LIST.now; rc=$?
    left=$($PY $D/vblist893.py --count)
    if [ "$left" -lt "$n" ]; then strikes=0; else strikes=$((strikes + 1)); fi
    say "score rc=$rc, $left line(s) left, strikes $strikes"
    continue
  fi
  [ $ended = 1 ] && [ -z "$cpu_pid" ] && [ "$cpu_made" = "$clips" ] && break
  sleep 60
done
if [ -n "$cpu_pid" ]; then wait $cpu_pid; fi
# the end: the CPU steps once more (each skips what it has), then the tables and the sheet
$H/fasth3-cpu $PY $D/audio893.py > $R/post/audio.log 2>&1; a=$?
$H/fasth3-cpu $PY $D/frames893.py > $R/post/frames.log 2>&1; f=$?
tables
left=$($PY $D/vblist893.py --count)
say "audio rc=$a frames rc=$f vbsum rc=$v time rc=$t sheet rc=$h, score lines left $left"
rc=0; [ "$a$f$v$t$h" = 00000 ] && [ "$left" = 0 ] || rc=1
echo "$rc $left" > $R/post.done
exit $rc
