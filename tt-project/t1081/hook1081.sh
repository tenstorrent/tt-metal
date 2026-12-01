#!/bin/bash
# t1081: the scoring beside and after the chain (chain1081.sh calls it; by hand: bash hook1081.sh <event> <commit>).
# Order since message id 2086 (amendment 3): the two dddd-vs-ddds cells first, each as soon as the job with its
# all-dense references has ended and its lossless copies are made, with its own `result:` note; then the cuts' cells.
#   timed-done  no timed decode is left to run: the 4 s dddd-vs-ddds cell, then the VBench list (one clip after
#               another, blx04's places only; it grows with the stream exports) beside the CPU stages of score1081.py
#               in slices through fasth3-cpu (its one place a task is free between slices, so the chain's lossless
#               copies of the last job are not held up). Before every slice: is the 10 s reference job in? Then its cell.
#   all-done    every job has ended: waits for a running timed-done, then the 10 s cell if not sent, the stages again
#               (the 10 s background pairs need the last job's dense clips), the VBench list again, then a first judge
#   score       by hand, detached (run 3943, 02:5x PST 12-01): timed-done's work, the wait for the 10 s reference job,
#               then all-done's work. The chain's own first timed-done (the script as it was before message id 2086)
#               waits on hook.hold and must never run: the hold file stays, and the chain is stopped at the last wake.
# Resumable: every stage skips what is on disk. No device, no timed clip beside it (the chain starts it only then).
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1081; P=/home/smarton/fasth3/tt-metal/tt-project
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; T=$P/harness/bin/ttp
ALL=stream,measure,frames,bg4,bg10,pairs,pages
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
logs() { ls $R/vb/*.log 2>/dev/null | wc -l; }
tell() {  # $1 the note, $2 a short line for the obligation (default: the note)
  local rc=0; $T note "$1" > /dev/null 2>&1 || rc=$?
  $T obligation progress o350 "${2:-$1}" > /dev/null 2>&1 || true; echo "note rc=$rc $(now): ${1:0:200}"
}
slices() {  # $1 stages in slices of about 5 minutes until nothing is left (exit 3 = more left); three failures in a
  local bad=0 rc  # row end it; $2 set: before each slice, the dddd-vs-ddds cell of a reference job that has ended
  while :; do
    [ -z "$2" ] || { dddd 4s lofi; dddd 10s d10; }
    rc=0; $P/harness/bin/fasth3-cpu $PY -I $D/score1081.py work $1 || rc=$?
    [ $rc = 0 ] && return 0
    if [ $rc = 3 ]; then bad=0; else bad=$((bad + 1)); echo "work $1 rc=$rc ($bad) $(now)"; [ $bad -lt 3 ] || return 1; fi
    sleep 15
  done
}
dddd() {  # $1 4s|10s, $2 the chain label whose job rendered that length's all-dense references: score, report, note once
  local w=$1 st=${1%s} job n
  [ ! -e $R/dddd-$w.sent ] || return 0
  n=$(cat $R/dddd-$w.tries 2>/dev/null || echo 0); [ "$n" -lt 3 ] || return 0
  job=$(grep -E "^$2\.[0-9]+ job=[0-9]+ status=completed exit=0 " $D/chain1081.results | tail -1)
  [ -n "$job" ] || return 0
  grep -qF "${job%% *} lossless copies rc=0" $D/chain1081.results || return 0
  job=$(echo "$job" | sed -E 's/^[^ ]+ job=([0-9]+) .* ([0-9]{2}:[0-9]{2} PST)$/job \1 ended \2/')
  echo "dddd $w starts $(now) ($job)"
  if slices dddd$st,bgd$st && $P/harness/bin/fasth3-cpu $PY -I $D/score1081.py dddd $w "$job" > $R/dddd-$w.note 2> $R/dddd-$w.err \
      && grep -q '^result: dddd-vs-ddds' $R/dddd-$w.note; then
    touch $R/dddd-$w.sent; tell "$(cat $R/dddd-$w.note)" "t1081: result note of cell dddd-vs-ddds-$w-20seeds sent $(now)"
  else
    echo $((n + 1)) > $R/dddd-$w.tries; echo "dddd $w failed (try $((n + 1))) $(now): $(tail -2 $R/dddd-$w.err 2>/dev/null)"
  fi
}
vb() {  # one list at a time, one clip at a time; the list holds the pairs' clips that have a stream export, so it is
  local rc i=0  # written and run again while clips are still to come (exit 4 of `lists`); scored clips are skipped
  while [ $i -lt 400 ]; do
    i=$((i + 1)); rc=0; $PY -I $D/score1081.py lists > $R/lists.out 2>&1 || rc=$?
    [ $rc = 0 ] || [ $rc = 4 ] || { echo "lists rc=$rc $(now): $(tail -1 $R/lists.out)"; return 1; }
    [ ! -s $R/vbench.list ] || flock $R/vbench.lock $P/harness/bin/fasth3-score --local --list $R/vbench.list >> $R/vbench.out 2>&1
    [ $rc = 4 ] || break
    sleep 60
  done
  echo "vbench list ended $(now): $(logs) logs ($(tail -1 $R/lists.out))"
}
timed_part() {
  echo $$ > $R/timed.pid
  dddd 4s lofi
  vb & V=$!
  slices $ALL prio; s=$?
  tell "t1081 scoring: the measures on the x264 veryfast crf 17 exports ended $(now) (rc $s; pixel band, shimmer, sound, kept frames, tile borders, background, stills, pairs); VBench runs one clip after another on blx04's places, $(logs) of 96 clips scored so far. No verdict of a cut yet."
  n=0; while kill -0 $V 2>/dev/null; do  # our own background list: a note an hour while it runs
    sleep 300; n=$((n + 1)); dddd 10s d10
    [ $((n % 12)) != 0 ] || tell "t1081 scoring: VBench $(logs) of 96 clips scored at $(now); the verdict follows the last clip and the look."
  done
  wait $V; dddd 10s d10
}
since() { awk '/^relaunch /{b=""; next} {b=b $0 "\n"} END{printf "%s", b}' $D/chain1081.results 2>/dev/null; }
wait_d10() {  # until the 10 s cell is sent, its scoring failed three times, the chain reports a failed job, or 6 h
  local n=0
  while [ $n -lt 360 ]; do
    dddd 10s d10
    [ ! -e $R/dddd-10s.sent ] || return 0
    [ "$(cat $R/dddd-10s.tries 2>/dev/null || echo 0)" -lt 3 ] || { echo "wait_d10: the 10 s cell's scoring failed three times $(now)"; return 1; }
    ! since | grep -qE 'chain stops|no job started|job cap|still held|input check failed' || { echo "wait_d10: the chain reports a failed job $(now)"; return 1; }
    [ ! -e $D/chain1081.safety_stop ] || { echo "wait_d10: safety stop $(now)"; return 1; }
    n=$((n + 1)); sleep 60
  done
  echo "wait_d10: no 10 s reference job after 6 h $(now)"; return 1
}
end_part() {
  dddd 10s d10
  slices $ALL prio
  vb
  $P/harness/bin/fasth3-cpu $PY -I $D/score1081.py judge > $R/judge.out 2>&1; echo "judge rc=$? $(now)"
  $PY -I $D/score1081.py brief
  tell "t1081 scoring ended $(now): every measure and $(logs) VBench clips are on disk, first table in /home/smarton/fasth3/private/streaming/vae-cuts/TABLE.txt. The look at the stills and the verdict of each cell follow."
}
runs() { local p; p=$(cat $R/timed.pid 2>/dev/null) && [ -n "$p" ] && grep -qa hook1081 /proc/$p/cmdline 2>/dev/null; }
echo "hook $1 starts $(now)"
case $1 in
  timed-done) if runs; then echo "hook timed-done: a scoring run is already at work (pid $(cat $R/timed.pid))"; else timed_part; rm -f $R/timed.pid; fi ;;
  all-done) while runs; do sleep 60; done; end_part ;;
  score) if runs; then echo "hook score: a scoring run is already at work"; exit 0; fi
    timed_part; wait_d10; echo "wait for the 10 s reference job ended rc=$? $(now)"; end_part; rm -f $R/timed.pid ;;
  *) echo "usage: hook1081.sh timed-done|all-done|score <commit>"; exit 2 ;;
esac
echo "hook $1 ends $(now)"
