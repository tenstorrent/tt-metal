#!/bin/bash
# t979 post steps (CPU only), run detached beside chain979a (from t972's after972.sh); a rerun resumes, every step
# skips what it has. Passes until the chain has ended and nothing is left; a cell is taken up once all its clips
# (both arms, its seeds) are on disk and at rest:
#   CPU steps   audio through sulphur's served export (audio979.py), first-pass PSNR and PCC and the look images
#               (frames979.py), one fasth3-cpu process at a time
#   scoring     3 streams of `fasth3-score --py vbbatch979.py <list> --max 4`, each in one of blx04's 4 places (shared
#               by all tasks), all on vblist979.py's one list: the 4-step Mystic reference cells first, a cell's fast
#               rows before its motion rows; a stream skips a line another one holds
#   tables      time979.py, the fasth3_ab table and fasth3-reconcile per cell, vbsum979.py, the sheet
# Read-out: /home/smarton/fasth3/data/t979/post/final.txt, rewritten after each pass that changed something.
# Markers in the data root: postfirst.done (the cells in cells979.FIRST have every score), post.done
# ("<rc> <score lines left> <cells whole>").
set -u
G=/home/smarton/fasth3/tt-metal; D=$G/tt-project/t979; R=/home/smarton/fasth3/data/t979
H=$G/tt-project/harness/bin; PY="$G/python_env/bin/python -I"; F=$R/post/final.txt
END=$(($(date +%s) + 7 * 3600))
mkdir -p $R/vb $R/post
say() { echo "[after979] $(TZ=America/Los_Angeles date '+%F %T %Z') $*"; }
ended() { [ -e $D/chain979a.done ] || [ "$(date +%s)" -gt $END ]; }
# How many of a list's lines no scorer holds (flock on the line's log).
unheld() {
  local k=0 c t d log
  while read -r c t d log; do [ -n "$log" ] && flock -n "$log" true 2> /dev/null && k=$((k + 1)); done < "$1"
  echo $k
}
if [ "${1:-}" = --stream ]; then
  L=$R/vb/list.$2.txt; idle=0; fin=0
  while :; do
    e=0; ended && e=1
    $PY $D/vblist979.py > $L; n=$(grep -c . $L)
    if [ "$n" -gt 0 ] && [ $idle -lt 5 ] && [ "$(unheld $L)" -gt 0 ]; then
      $H/fasth3-score --py $D/vbbatch979.py $L --max 4; say "stream $2: score rc=$? ($n line(s) were left)"
      $PY $D/vblist979.py > $L
      if [ "$(grep -c . $L)" = "$n" ]; then idle=$((idle + 1)); sleep 60; else idle=0; fi
    elif [ $e = 1 ] && [ $fin = 1 ] && { [ "$n" = 0 ] || [ $idle -ge 5 ]; }; then break
    else [ $e = 1 ] && fin=1; sleep 60; fi # the last cell's clips count once at rest for 45 s
  done
  say "stream $2 ended: $(grep -c . $L) line(s) left"
  exit 0
fi

a=-; f=-
tables() {
  $PY $D/vbsum979.py > $R/post/vbsum.txt 2>&1; v=$?
  $PY $D/time979.py > $R/post/time.tmp 2> $R/post/time.err; t=$?
  if [ $t = 0 ]; then mv $R/post/time.tmp $R/post/time.txt; else rm -f $R/post/time.tmp; fi
  $PY $D/time979.py --json > $R/post/time.json 2> /dev/null
  $PY $D/time979.py --ab $R/post/ab 2> /dev/null
  $PY $D/sheet979.py > $R/post/sheet.log 2>&1; h=$?
  {
    echo "== after979 $(TZ=America/Los_Angeles date '+%F %H:%M PST'): $*"
    echo "== chain"; cat $D/chain979a.results 2> /dev/null
    echo "== speed"; cat $R/post/time.txt 2> /dev/null; cat $R/post/time.err 2> /dev/null
    for c in $R/post/ab/*.jsonl; do
      [ -s $c ] && grep -q '"arm": *"sol"' $c || continue
      echo "== $(basename $c .jsonl): fasth3_ab table"; $PY $D/fasth3_ab.py table $c 2>&1
      echo "-- fasth3-reconcile (dense against Sol; parts forwards,set-up): $($PY $D/fasth3_ab.py table $c --reconcile dense sol forwards,set-up 2>&1 | $H/fasth3-reconcile 2>&1 | tail -1; echo "rc=${PIPESTATUS[1]}")"
    done
    echo "== VBench (stage: $($PY $D/vblist979.py --stage): cells whole, lines left, lines left of the first cells)"; cat $R/post/vbsum.txt
    echo "== audio"; tail -90 $R/post/audio.log 2> /dev/null
    echo "== first pass"; tail -20 $R/post/frames.log 2> /dev/null
    echo "== steps: audio rc=$a frames rc=$f vbsum rc=$v time rc=$t sheet rc=$h"
  } > $F.tmp 2>&1
  mv $F.tmp $F
}

rm -f $R/post.done
PIDS=""
for i in 1 2 3; do bash $D/after979.sh --stream $i > $R/post/stream$i.log 2>&1 & PIDS="$PIDS $!"; sleep 3; done
alive() { local p; for p in $PIDS; do kill -0 $p 2> /dev/null && return 0; done; return 1; }
seen=-; left0=-; total=$($PY -c "import sys; sys.path.insert(0, '$D'); import cells979 as C; print(len(C.IDS))")
while :; do
  read -r whole left first <<< "$($PY $D/vblist979.py --stage)"
  if [ "$whole" != "$seen" ]; then
    $H/fasth3-cpu $PY $D/audio979.py > $R/post/audio.log 2>&1; a=$?
    $H/fasth3-cpu $PY $D/frames979.py > $R/post/frames.log 2>&1; f=$?
    seen=$whole; left0=$left; tables "$whole cell(s) on disk: CPU steps made"; say "$whole cell(s): audio rc=$a frames rc=$f"
  fi
  if [ "$first" = 0 ] && [ ! -e $R/postfirst.done ]; then
    tables "the first cells (4-step Mystic reference jobs) have every score"
    $PY $D/vbsum979.py --line > $R/postfirst.done.tmp 2>&1; mv $R/postfirst.done.tmp $R/postfirst.done
    say "the first cells have every score"
  fi
  if [ "$left" != "$left0" ]; then left0=$left; tables "$left score line(s) left of the $whole cell(s) on disk"; fi
  if ended && [ "$whole" = "$total" ] && [ "$left" = 0 ]; then break; fi
  alive || break
  sleep 60
done
wait
read -r whole left first <<< "$($PY $D/vblist979.py --stage)"
tables "ended: the chain is over and the scoring streams have stopped"
rc=0; [ "$a$f$v$t$h" = 00000 ] && [ "$left" = 0 ] && [ "$whole" = "$total" ] || rc=1
echo "$rc $left $whole" > $R/post.done
say "ended rc=$rc: $whole of $total cells whole, $left score line(s) left"
exit $rc
