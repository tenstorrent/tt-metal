#!/bin/bash
# t974 post steps (CPU only), run by chain974.sh once a plan's clips are on disk (from t972's after972.sh, made
# linear: the clips are all there when it starts); a rerun resumes, every step skips what it has.
#   post974.sh <plan: m|l>
#   CPU steps   audio through sulphur's served export (audio974.py), first-pass PSNR and PCC and the look images
#               (frames974.py), one fasth3-cpu process at a time
#   scoring     `fasth3-score --py vbbatch974.py <list>`: a list's clips one after another in one of blx04's 4
#               places; the three fast dimensions first, then motion_smoothness, 4 clips a call
#   tables      time974.py, the fasth3_ab table per cell, vbsum974.py, the sheet
# Read-out: <root>/post/final.txt (root: /home/smarton/fasth3/data/t974, plan l: its plan-l folder), rewritten after
# each step. Markers in the root: postfast.done (the fast rows of every cell are scored: the landing's wait),
# post.done ("<rc> <score lines left>").
set -u
PL=${1:?plan}
G=/home/smarton/fasth3/tt-metal; D=$G/tt-project/t974; DATA=/home/smarton/fasth3/data/t974
R=$DATA; [ $PL = m ] || R=$DATA/plan-$PL
H=$G/tt-project/harness/bin; PY="$G/python_env/bin/python -I"; F=$R/post/final.txt
export T974_POST_PLAN=$PL
mkdir -p $R/vb $R/post
say() { echo "[post974] $(TZ=America/Los_Angeles date '+%F %T %Z') $*"; }
lines() { $PY $D/vblist974.py --part $1; return 0; }
a=-; f=-; v=-; t=-; h=-
tables() {
  $PY $D/vbsum974.py > $R/post/vbsum.txt 2>&1; v=$?
  $PY $D/time974.py > $R/post/time.tmp 2> $R/post/time.err; t=$?
  if [ $t = 0 ]; then mv $R/post/time.tmp $R/post/time.txt; else rm -f $R/post/time.tmp; fi
  $PY $D/time974.py --json > $R/post/time.json 2> /dev/null
  $PY $D/sheet974.py > $R/post/sheet.log 2>&1; h=$?
  {
    echo "== post974 $PL $(TZ=America/Los_Angeles date '+%F %H:%M PST'): $*"
    echo "== chain"; cat $D/chain974$PL.results 2> /dev/null
    echo "== problems"; cat $DATA/out/$PL/problems.txt 2> /dev/null || echo none
    echo "== speed"; cat $R/post/time.txt 2> /dev/null; cat $R/post/time.err 2> /dev/null
    for c in $DATA/out/$PL/f*_*/; do
      [ -s $c/results.jsonl ] || continue
      echo "== $(basename $c): fasth3_ab table"; $PY $D/fasth3_ab.py table $c/results.jsonl 2>&1
    done
    echo "== VBench (stage: $($PY $D/vblist974.py --stage): clips, not there, fast lines left, lines left)"; cat $R/post/vbsum.txt
    echo "== audio"; tail -60 $R/post/audio.log 2> /dev/null
    echo "== first pass"; tail -12 $R/post/frames.log 2> /dev/null
    echo "== steps: audio rc=$a frames rc=$f vbsum rc=$v time rc=$t sheet rc=$h"
  } > $F.tmp 2>&1
  mv $F.tmp $F
}
score() { # <part> <max clips a call, or 0>: until no line is left or 3 calls in a row scored nothing
  local part=$1 max=$2 n left idle=0
  while :; do
    lines $part > $R/vb/list.$part.txt; n=$(grep -c . $R/vb/list.$part.txt)
    [ "$n" -gt 0 ] && [ $idle -lt 3 ] || break
    say "scoring $n $part line(s) in one place"
    if [ $max = 0 ]; then $H/fasth3-score --py $D/vbbatch974.py $R/vb/list.$part.txt
    else $H/fasth3-score --py $D/vbbatch974.py $R/vb/list.$part.txt --max $max; fi
    say "score rc=$? ($part)"
    left=$(lines $part | grep -c .)
    if [ "$left" = "$n" ]; then idle=$((idle + 1)); sleep 60; else idle=0; fi
    tables "$part rows: $left line(s) left"
  done
}
rm -f $R/post.done
tables "started"
sleep 50 # cells974.ready: a clip counts once it has been at rest for 45 s
$H/fasth3-cpu $PY $D/audio974.py > $R/post/audio.log 2>&1; a=$?
$H/fasth3-cpu $PY $D/frames974.py > $R/post/frames.log 2>&1; f=$?
tables "CPU steps made"; say "audio rc=$a frames rc=$f"
score fast 0
if [ "$(lines fast | grep -c .)" = 0 ]; then
  $PY $D/vbsum974.py --line > $R/postfast.done.tmp 2>&1; mv $R/postfast.done.tmp $R/postfast.done; say "fast rows scored"
fi
score ms 4
tables "ended"
read -r clips miss fast left <<< "$($PY $D/vblist974.py --stage)"
rc=0; [ "$a$f$v$t$h" = 00000 ] && [ "$left" = 0 ] && [ "$miss" = 0 ] || rc=1
echo "$rc $left" > $R/post.done
say "ended rc=$rc: $clips clips on disk ($miss not there), $left score line(s) left"
exit $rc
