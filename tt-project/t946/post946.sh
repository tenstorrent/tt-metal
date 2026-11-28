#!/bin/bash
# t946 post-processing (CPU only; t900's post900.sh and final900.sh without the wait loop: chain946.sh runs it after
# its job; a rerun resumes, every step skips what it has).
#   seeds 0, 1  #900's clips of the same cell (dense, sol10np, sol22), linked beside this task's seeds 2-4; their
#               VBench logs copied
#   CPU steps   audio through sulphur's served export (audio946.py), PSNR and look images (frames946.py), corner
#               look (corner946.py), one fasth3-cpu process at a time
#   tables      time946.py and fasth3-reconcile (seeds 2-4: this task's results.jsonl), vbsum946.py, the sheet
#   scoring     `fasth3-score --local --list` on blx04's shared places: the fast parts, then motion_smoothness
# Read-out: /home/smarton/fasth3/data/t946/post/final.txt, rewritten after each stage. Markers in the data root:
# postcpu.done, postfast.done (the fast parts are scored), post.done ("<rc> <score lines left>").
G=/home/smarton/fasth3/tt-metal; D=$G/tt-project/t946; R=/home/smarton/fasth3/data/t946; O=/home/smarton/fasth3/data/t900
H=$G/tt-project/harness/bin; S=$R/sheet; C=$R/out/f243_t2v
PY="$G/python_env/bin/python -I"; F=$R/post/final.txt
mkdir -p $R/vb $R/post
rm -f $R/post.done $R/postcpu.done $R/postfast.done
say() { echo "[post946] $(TZ=America/Los_Angeles date '+%F %T %Z') $*"; }
for a in dense sol10np sol22; do for s in 0 1; do
  for e in mp4 audio.npy; do [ -e $C/${a}_s$s.$e ] || ln -s $O/out/f243_t2v/${a}_s$s.$e $C/; done
  for p in fast ms; do f=f243_t2v__${a}_s$s.$p.log; [ -e $R/vb/$f ] || [ ! -e $O/vb/$f ] || cp $O/vb/$f $R/vb/; done
done; done
echo "0 1 2 3 4" > $R/vb/seeds.txt
tables() {
  $PY $D/vbsum946.py > $R/post/vbsum.txt 2>&1; v=$?
  $PY $D/time946.py > $R/post/time.tmp 2> $R/post/time.err; t=$?
  if [ $t = 0 ]; then mv $R/post/time.tmp $R/post/time.txt; else rm -f $R/post/time.tmp; fi
  $PY $D/time946.py --json > $R/post/time.json 2>/dev/null
  $PY $D/sheet946.py > $R/post/sheet.log 2>&1; h=$?
  {
    echo "== final946 $(TZ=America/Los_Angeles date '+%F %H:%M PST'): $*"
    echo "== chain"; cat $D/chain946.results 2>/dev/null; ls $D/*.safety_stop 2>/dev/null
    echo "== speed (seeds 2-4: this task's job)"; cat $R/post/time.txt 2>/dev/null; cat $R/post/time.err 2>/dev/null
    echo "== fasth3-reconcile (dense against the arm; parts forwards,set-up)"
    for a in sol10np sol22; do
      grep -q "\"arm\": \"$a\"" $C/results.jsonl || continue
      echo "-- $a: $($PY $D/fasth3_ab.py table $C/results.jsonl --reconcile dense $a forwards,set-up 2>&1 | $H/fasth3-reconcile 2>&1 | tail -1; echo "rc=${PIPESTATUS[1]}")"
    done
    echo "== fasth3_ab table"; $PY $D/fasth3_ab.py table $C/results.jsonl 2>&1
    echo "== VBench (seeds $(cat $R/vb/seeds.txt); stage: $($PY $D/vblist946.py --stage))"; cat $R/post/vbsum.txt
    echo "== audio"; tail -60 $R/post/audio.log 2>/dev/null
    echo "== first pass"; tail -12 $R/post/frames.log 2>/dev/null
    echo "== corner look"; tail -14 $R/post/corner.log 2>/dev/null
    echo "== steps: audio rc=$a frames rc=$f corner rc=$c vbsum rc=$v time rc=$t sheet rc=$h $S/index.html"
  } > $F.tmp 2>&1
  mv $F.tmp $F
}
$H/fasth3-cpu $PY $D/audio946.py > $R/post/audio.log 2>&1; a=$?
$H/fasth3-cpu $PY $D/frames946.py > $R/post/frames.log 2>&1; f=$?
$H/fasth3-cpu $PY $D/corner946.py > $R/post/corner.log 2>&1; c=$?
tables "CPU steps made, nothing scored yet"; echo "$a$f$c" > $R/postcpu.done
say "CPU steps: audio rc=$a frames rc=$f corner rc=$c"
ttp progress report result --key t946-post-cpu "t946 post: audio, first pass and look images made (rc $a $f $c); read-out $F" || true
for part in fast ms; do
  $PY $D/vblist946.py --part $part > $R/vb/list.$part.txt
  n=$(grep -c . $R/vb/list.$part.txt)
  if [ "$n" -gt 0 ]; then
    say "scoring $n $part line(s)"
    $H/fasth3-score --local --list $R/vb/list.$part.txt; say "score rc=$? ($part)"
  fi
  tables "$part part scored: $($PY $D/vblist946.py --stage) (clips, not there, fast lines left, lines left)"
  if [ $part = fast ]; then
    echo "$($PY $D/vblist946.py --stage)" > $R/postfast.done
    ttp progress report result --key t946-post-fast "t946 post: fast VBench parts scored; $($PY $D/vbsum946.py --line 2>&1 | tail -1); read-out $F" || true
  fi
done
read -r clips miss fast left <<< "$($PY $D/vblist946.py --stage)"
rc=0; [ "$a$f$c$v$t$h" = 000000 ] && [ "$left" = 0 ] && [ "$miss" = 0 ] || rc=1
echo "$rc $left" > $R/post.done
say "ended rc=$rc: $clips clips on disk ($miss not there), $left score line(s) left"
exit $rc
