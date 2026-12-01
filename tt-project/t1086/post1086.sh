#!/bin/bash
# t1086 post: the measures of score1086.py, between and after the chain's blx04 jobs.
#   launched with: ttp detach post1086 --idle-ok "waits on the blx04 broker chain" -- bash post1086.sh
# A cell is measured once its 3 crc-checked lossless copies are in data/t1086/exports (or, after the chain ended,
# with the clips it has): export x264 veryfast crf 17, shimmer_p90 on the full frame and in the window, then its own
# `ttp note "result: ..."` and a fresh TABLE.txt. No measure runs while a job of ours is on the device: the work is
# cut in slices of about a minute and the broker is asked before each (a job loads the model for longer than that
# before its first timed clip). After the last cell note: VBench on the counted clips through fasth3-score (its own
# CPUs, one clip at a time), beside it the export share, sound, background, pairs and stills, then the table.
# Markers: post1086.noted.<cell>, post1086.measured (the table holds every measure but VBench), post1086.done (exit
# code; 0 = VBench in the table too). Safe to start again: every step skips what is on disk.
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); P=/home/smarton/fasth3/tt-metal/tt-project; R=${T1086_DATA:-/home/smarton/fasth3/data/t1086}
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; CPU=$P/harness/bin/fasth3-cpu; S=$D/score1086.py
N=post1086; LOG=$D/$N.log; M=$D/$N.done; rm -f "$M"
trap 'echo $? > "$M"' EXIT
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
say() { echo "[post] $* $(now)" >> $LOG; }
mine_running() {  # 0: a job of this task is on the device, or the broker did not answer (then stay off)
  local out id
  out=$(tt-device-mcp status 2>/dev/null) || return 0
  id=$(awk '/^RUNNING/ { r = 1; next } /^QUEUED/ { r = 0 } r && $1 ~ /^[0-9]+$/ { print $1; exit }' <<< "$out")
  [ -n "$id" ] && grep -q "job[[:space:]]$id\$" $D/chain1086.state 2>/dev/null
}
copies() { ls $R/exports/$1-*.mp4 2>/dev/null | grep -vc '\.tmp\.mp4' || true; }
say "start"
n=0
while :; do
  cd=0; [ -e $D/chain1086.done ] && cd=1
  left=0; did=0
  for c in ddds-1344 dddd-1344 ddds-1024 dddd-1024 dense6-1024; do
    [ -e $D/$N.noted.$c ] && continue
    have=$(copies $c)
    if [ "$have" -ge 3 ] || { [ $cd = 1 ] && [ "$have" -ge 1 ]; }; then
      left=1
      mine_running && break
      rc=0; T1086_CELL=$c T1086_SLICE_S=60 $CPU $PY -I $S work clips >> $LOG 2>&1 || rc=$?
      did=1
      if [ $rc = 0 ]; then
        T=$($PY -I $S notes $c 2>> $LOG) || T=
        if [ -n "$T" ]; then
          ttp note "result: $T" >> $LOG 2>&1 || say "the note of $c was not sent"
          echo "$T" > $D/$N.noted.$c
        else
          say "no note text for $c (no counted clip?)"; echo "none" > $D/$N.noted.$c
        fi
        $PY -I $S table >> $LOG 2>&1 || say "table failed after $c"
        ttp progress report result --key t1086-cell-$c "t1086 cell $c measured: ${T:0:300}" >> $LOG 2>&1 || true
      elif [ $rc != 3 ]; then
        say "clips of $c failed rc=$rc"; ttp progress report failure --key t1086-post "t1086 measures: clips of $c failed rc=$rc ($LOG)" || true; exit 31
      fi
      break
    elif [ $cd = 0 ]; then
      left=1
    fi
  done
  [ $left = 1 ] || break
  [ $did = 1 ] || { n=$((n + 1)); [ $n -le 960 ] || { say "8 h without the chain's end"; exit 21; }; sleep 30; }
done
say "cell notes out (chain ended $(cat $D/chain1086.done 2> /dev/null))"
# the jobs that ran: id, the broker's runtime and status (for the table's job count and box-minutes)
for id in $(sort -un $D/chain1086.ran 2> /dev/null); do
  tt-device-mcp status 2> /dev/null | awk -v id=$id '$3 == id && $6 ~ /^[0-9.]+s$/ { sub(/s$/, "", $6); printf "{\"job\": %s, \"runtime_s\": %s, \"status\": \"%s\", \"exit\": \"%s\"}\n", id, $6, $8, $9 }'
done > $D/jobs.jsonl.tmp || true
[ -s $D/jobs.jsonl.tmp ] && mv $D/jobs.jsonl.tmp $D/jobs.jsonl || rm -f $D/jobs.jsonl.tmp
# VBench after the cell notes: one list, one clip at a time in one of the box's 4 scoring places
$PY -I $S lists >> $LOG 2>&1 || say "lists failed"
VB=
if [ -s $R/vbench.list ]; then
  ( rc=0; ${T1086_SCORE:-$P/harness/bin/fasth3-score} --local --list $R/vbench.list >> $D/$N.vbench.log 2>&1 || rc=$?; echo $rc > $D/$N.vbench.rc ) &
  VB=$!
fi
rc=0; T1086_SLICE_S=14400 $CPU $PY -I $S work share,sound,bg,pairs,stills >> $LOG 2>&1 || rc=$?
say "share, sound, background, pairs, stills rc=$rc"
$PY -I $S table >> $LOG 2>&1 || say "table failed"
echo $rc > $D/$N.measured
ttp progress report $([ $rc = 0 ] && echo result || echo failure) --key t1086-measures "t1086 measures ended rc=$rc: /home/smarton/fasth3/private/streaming/shimmer-dense/TABLE.txt, pairs/ and clips/ beside it; VBench still runs" >> $LOG 2>&1 || true
[ -z "$VB" ] || wait $VB || true
say "VBench rc=$(cat $D/$N.vbench.rc 2> /dev/null)"
$PY -I $S table >> $LOG 2>&1 || say "table failed"
[ $rc = 0 ] || exit 32
[ "$(cat $D/$N.vbench.rc 2> /dev/null)" = 0 ] || exit 33
exit 0
