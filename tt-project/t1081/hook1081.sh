#!/bin/bash
# t1081: the scoring beside and after the chain (chain1081.sh calls it; by hand: bash hook1081.sh <event> <commit>).
#   timed-done  no timed decode is left to run: the VBench list (one clip after another, blx04's places only), and the
#               CPU stages of score1081.py in slices through fasth3-cpu (its one place a task is free between slices,
#               so the chain's lossless copies of the last job are not held up)
#   all-done    every job has ended: the stages again (the 10 s background pairs need the last job's dense clips),
#               the VBench list again for clips that came late, then a first judge
# Resumable: every stage skips what is on disk. No device, no timed clip beside it (the chain starts it only then).
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1081; P=/home/smarton/fasth3/tt-metal/tt-project
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
logs() { ls $R/vb/*.log 2>/dev/null | wc -l; }
tell() { ttp note "$1" > /dev/null 2>&1 || true; ttp obligation progress o350 "$1" > /dev/null 2>&1 || true; echo "$1"; }
stages() {  # slices of about 5 minutes until nothing is left (exit 3 = more left); three failures in a row end it
  local bad=0 rc
  while :; do
    rc=0; $P/harness/bin/fasth3-cpu $PY -I $D/score1081.py work $1 || rc=$?
    [ $rc = 0 ] && return 0
    if [ $rc = 3 ]; then bad=0; else bad=$((bad + 1)); echo "work $1 rc=$rc ($bad) $(now)"; [ $bad -lt 3 ] || return 1; fi
    sleep 15
  done
}
vb() {  # one list, one clip at a time; a second caller waits for the first
  $PY -I $D/score1081.py lists || return 1
  flock $R/vbench.lock $P/harness/bin/fasth3-score --local --list $R/vbench.list >> $R/vbench.out 2>&1
  echo "vbench list ended rc=$? $(now): $(ls $R/vb/*.log 2>/dev/null | wc -l) logs"
}
echo "hook $1 starts $(now)"
case $1 in
  timed-done)
    vb & V=$!
    stages measure,frames,bg4,bg10,pairs,pages; s=$?
    tell "t1081 scoring: the measures on the lossless copies ended $(now) (rc $s; pixel band, shimmer, sound, kept frames, tile borders, background, stills); VBench runs one clip after another on blx04's places, $(logs) clips scored so far. No verdict yet."
    n=0; while kill -0 $V 2>/dev/null; do  # our own background list: a note an hour while it runs
      sleep 300; n=$((n + 1)); [ $((n % 12)) != 0 ] || tell "t1081 scoring: VBench $(logs) clips scored at $(now); the verdict follows the last clip and the look."
    done
    wait $V ;;
  all-done)
    stages measure,frames,bg4,bg10,pairs,pages
    vb
    $P/harness/bin/fasth3-cpu $PY -I $D/score1081.py judge > $R/judge.out 2>&1; echo "judge rc=$? $(now)"
    $PY -I $D/score1081.py brief
    tell "t1081 scoring ended $(now): every measure and $(logs) VBench clips are on disk, first table in /home/smarton/fasth3/private/streaming/vae-cuts/TABLE.txt. The look at the stills and the verdict of each cell follow." ;;
  *) echo "usage: hook1081.sh timed-done|all-done <commit>"; exit 2 ;;
esac
echo "hook $1 ends $(now)"
