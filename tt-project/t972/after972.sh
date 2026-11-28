#!/bin/bash
# t972 post steps (CPU only), run detached beside chain972 (from t946's post946.sh); a rerun resumes, every step
# skips what it has. Passes until the chain has ended and nothing is left; a cell is taken up once its `done` file
# is there (dense and Sol of a cell are then scored in the same list, on the same route):
#   CPU steps   audio through sulphur's served export (audio972.py), first-pass PSNR and PCC and the look images
#               (frames972.py), one fasth3-cpu process at a time
#   scoring     `fasth3-score --py vbbatch972.py <list>`: a list's clips one after another in one of blx04's 4
#               places (see vbbatch972.py for why); the three fast dimensions, motion_smoothness beside in a
#               second stream (`--ms`), 4 clips a call
#   tables      time972.py, the fasth3_ab table and fasth3-reconcile per cell, vbsum972.py, the sheet
# Read-out: /home/smarton/fasth3/data/t972/post/final.txt, rewritten after each pass that changed something.
# Markers in the data root: postfast.<frames>.done (both cells of that length have their fast rows), post.done
# ("<rc> <score lines left>").
set -u
G=/home/smarton/fasth3/tt-metal; D=$G/tt-project/t972; R=/home/smarton/fasth3/data/t972
H=$G/tt-project/harness/bin; PY="$G/python_env/bin/python -I"; F=$R/post/final.txt
END=$(($(date +%s) + 6 * 3600))
mkdir -p $R/vb $R/post
say() { echo "[after972] $(TZ=America/Los_Angeles date '+%F %T %Z') $*"; }
ended() { [ -e $D/chain972.done ] || [ "$(date +%s)" -gt $END ]; }
# The score lines of one part, only of cells whose clips are all on disk.
lines() {
  $PY $D/vblist972.py --part $1 | while read -r clip rest; do
    [ -e "$(dirname "$clip")/done" ] && echo "$clip $rest"
  done
  return 0
}

# How many of a list's lines no scorer holds (flock on the line's log).
unheld() {
  local k=0 c t d log
  while read -r c t d log; do [ -n "$log" ] && flock -n "$log" true 2> /dev/null && k=$((k + 1)); done < "$1"
  echo $k
}
if [ "${1:-}" = --ms ]; then
  idle=0
  while :; do
    e=0; ended && e=1
    lines ms > $R/vb/list.ms.txt; n=$(grep -c . $R/vb/list.ms.txt)
    read -r _ _ fast _ <<< "$($PY $D/vblist972.py --stage)"
    if [ "${fast:-0}" -gt 0 ] && [ ! -e $R/vb/fast.stopped ]; then sleep 30 # the fast rows go first: a landing waits on them
    elif [ "$n" -gt 0 ] && [ $idle -lt 5 ]; then
      say "scoring up to 4 of $n motion line(s) in one place"; $H/fasth3-score --py $D/vbbatch972.py $R/vb/list.ms.txt --max 4; say "score rc=$? (ms)"
      lines ms > $R/vb/list.ms.txt
      if [ "$(grep -c . $R/vb/list.ms.txt)" = "$n" ]; then idle=$((idle + 1)); sleep 60; else idle=0; fi
    elif [ $e = 1 ]; then break
    else sleep 30; fi
  done
  say "motion stream ended: $(grep -c . $R/vb/list.ms.txt) line(s) left"
  exit 0
fi

a=-; f=-
tables() {
  $PY $D/vbsum972.py > $R/post/vbsum.txt 2>&1; v=$?
  $PY $D/time972.py > $R/post/time.tmp 2> $R/post/time.err; t=$?
  if [ $t = 0 ]; then mv $R/post/time.tmp $R/post/time.txt; else rm -f $R/post/time.tmp; fi
  $PY $D/time972.py --json > $R/post/time.json 2> /dev/null
  $PY $D/sheet972.py > $R/post/sheet.log 2>&1; h=$?
  {
    echo "== after972 $(TZ=America/Los_Angeles date '+%F %H:%M PST'): $*"
    echo "== chain"; cat $D/chain972.results 2> /dev/null
    echo "== speed"; cat $R/post/time.txt 2> /dev/null; cat $R/post/time.err 2> /dev/null
    for c in $R/out/f*_*/; do
      [ -s $c/results.jsonl ] || continue
      echo "== $(basename $c): fasth3_ab table"; $PY $D/fasth3_ab.py table $c/results.jsonl 2>&1
      grep -q '"arm": *"sol"' $c/results.jsonl || continue
      echo "-- $(basename $c) fasth3-reconcile (dense against Sol; parts forwards,set-up): $($PY $D/fasth3_ab.py table $c/results.jsonl --reconcile dense sol forwards,set-up 2>&1 | $H/fasth3-reconcile 2>&1 | tail -1; echo "rc=${PIPESTATUS[1]}")"
    done
    echo "== VBench (stage: $($PY $D/vblist972.py --stage): clips, not there, fast lines left, lines left)"; cat $R/post/vbsum.txt
    echo "== audio"; tail -60 $R/post/audio.log 2> /dev/null
    echo "== first pass"; tail -12 $R/post/frames.log 2> /dev/null
    echo "== steps: audio rc=$a frames rc=$f vbsum rc=$v time rc=$t sheet rc=$h"
  } > $F.tmp 2>&1
  mv $F.tmp $F
}

rm -f $R/post.done $R/vb/fast.stopped
bash $D/after972.sh --ms > $R/post/ms.log 2>&1 &
MS=$!
seen=0; fails=0
while :; do
  e=0; ended && e=1
  cells=$(ls $R/out/f*_*/done 2> /dev/null | wc -l)
  if [ "$cells" != "$seen" ]; then
    sleep 50 # cells972.ready: a clip counts once it has been at rest for 45 s
    $H/fasth3-cpu $PY $D/audio972.py > $R/post/audio.log 2>&1; a=$?
    $H/fasth3-cpu $PY $D/frames972.py > $R/post/frames.log 2>&1; f=$?
    seen=$cells; tables "$cells cell(s) on disk: CPU steps made"; say "$cells cell(s): audio rc=$a frames rc=$f"
  fi
  lines fast > $R/vb/list.fast.txt; n=$(grep -c . $R/vb/list.fast.txt)
  for L in 158 243; do # a length's marker: both cells on disk and none of their fast lines left, whoever scored them
    [ -e $R/out/f${L}_ref/done ] && [ -e $R/out/f${L}_t2v/done ] && ! grep -q "/f${L}_" $R/vb/list.fast.txt || continue
    [ -e $R/postfast.$L.done ] && continue
    tables "fast rows of the $L-frame cells scored"
    $PY $D/vbsum972.py --line > $R/postfast.$L.done.tmp 2>&1; mv $R/postfast.$L.done.tmp $R/postfast.$L.done
    say "fast rows of the $L-frame cells scored"
  done
  if [ "$n" -gt 0 ] && [ $fails -lt 3 ] && [ "$(unheld $R/vb/list.fast.txt)" -gt 0 ]; then
    say "scoring $n fast line(s) in one place"; $H/fasth3-score --py $D/vbbatch972.py $R/vb/list.fast.txt; v=$?; say "score rc=$v (fast)"
    if [ $v = 0 ]; then fails=0; else fails=$((fails + 1)); sleep 60; fi
    tables "fast rows: $(lines fast | grep -c .) line(s) left of the cells on disk"
  elif [ "$n" -gt 0 ] && [ $fails -lt 3 ]; then sleep 30 # another scorer of ours holds every line left
  elif [ $e = 1 ]; then break
  else sleep 30; fi
done
touch $R/vb/fast.stopped # the fast stream is over: the motion stream need not wait for it
wait $MS
tables "ended: the chain is over and both scoring streams have stopped"
read -r clips miss fast left <<< "$($PY $D/vblist972.py --stage)"
rc=0; [ "$a$f$v$t$h" = 00000 ] && [ "$left" = 0 ] && [ "$miss" = 0 ] || rc=1
echo "$rc $left" > $R/post.done
say "ended rc=$rc: $clips clips on disk ($miss not there), $left score line(s) left"
exit $rc
