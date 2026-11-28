#!/bin/bash
# t900 post-processing, detached beside the job chain (from t893's post893.sh): no device work.
# Launch: ttp detach post900 --idle-ok "waits on the chain's clips" -- bash tt-project/t900/post900.sh
# Scoring runs on blx04's shared places through `fasth3-score --local --list`, two lines at a time, so the order of
# vblist900.py (every fast part first, a seed's four arms side by side) is taken again after each pair. Beside it,
# whenever new clips are on disk: the audio export and measurement, then the PSNR and look images (one fasth3-cpu
# process at a time), then the tables (vbsum900.py; time900.py when that file is there) and the sheet.
# Milestones, each with a line to `ttp progress report result --key t900-post-<name>`:
#   fast    every clip expected is on disk, its fast part scored, its audio and images made   (postfast.done)
#   scored  every part of every clip is scored                                                (postscored.done)
#   end     the chain has ended and nothing is left to do, or nothing left scores             (post.done: "<rc> <lines left>")
# The markers are in the data root (/home/smarton/fasth3/data/t900); postfast.done and postscored.done hold the count
# of clips they stand for, so more seeds landing later report again. The chain's end is chain900.done beside this
# file (or the file $CHAIN_RC, if that is set). A rerun resumes: every step skips what it has.
G=/home/smarton/fasth3/tt-metal; D=$G/tt-project/t900
R=${T900_POST_ROOT:-/home/smarton/fasth3/data/t900}; S=${T900_POST_SHEET:-/home/smarton/fasth3/private/sol10-sheet}
H=$G/tt-project/harness/bin
PY="$G/python_env/bin/python -I"
LIST=$R/vb/list.txt
mkdir -p $R/vb $R/post
rm -f $R/post.done
say() { echo "[post900] $(TZ=America/Los_Angeles date '+%F %T %Z') $*"; }
rep() { local k=$1; shift; ttp progress report result --key t900-post-$k "$*" || true; }
ended() { [ -e $D/chain900.done ] || { [ -n "$CHAIN_RC" ] && [ -e "$CHAIN_RC" ]; }; }
tables() {
  $PY $D/vbsum900.py > $R/post/vbsum.txt 2>&1; v=$?
  t=0
  if [ -e $D/time900.py ]; then  # optional: a failed run keeps the last good table, its messages are in time.err
    $PY $D/time900.py > $R/post/time.tmp 2> $R/post/time.err; t=$?
    if [ $t = 0 ]; then mv $R/post/time.tmp $R/post/time.txt; else rm -f $R/post/time.tmp; fi
  fi
  $PY $D/sheet900.py > $R/post/sheet.log 2>&1; h=$?
}
cpu_steps() {
  $H/fasth3-cpu $PY $D/audio900.py > $R/post/audio.log 2>&1; echo "$(date -u '+%F %T') audio rc=$?" >> $R/post/steps.rc
  $H/fasth3-cpu $PY $D/frames900.py > $R/post/frames.log 2>&1; echo "$(date -u '+%F %T') frames rc=$?" >> $R/post/steps.rc
}
strikes=0; cpu_pid=; cpu_seen=-1; cpu_made=-1
while :; do
  end=0; ended && end=1
  $PY $D/vblist900.py > $LIST.tmp && mv $LIST.tmp $LIST
  n=$(grep -c . $LIST)
  read -r clips miss fast all <<< "$($PY $D/vblist900.py --stage)"
  if [ -n "$cpu_pid" ] && ! jobs -pr | grep -qx "$cpu_pid"; then wait $cpu_pid 2>/dev/null; cpu_pid=; cpu_made=$cpu_seen; tables; fi
  if [ -z "$cpu_pid" ] && [ "$clips" != "$cpu_made" ]; then cpu_steps & cpu_pid=$!; cpu_seen=$clips; fi
  if [ "$miss" = 0 ] && [ "$cpu_made" = "$clips" ]; then
    if [ "$fast" = 0 ] && [ "$(cat $R/postfast.done 2>/dev/null)" != "$clips" ]; then
      tables; echo "$clips" > $R/postfast.done
      line="t900 post: $clips clips on disk, fast VBench parts scored, audio and look images made; $($PY $D/vbsum900.py --line); sheet $S/index.html"
      say "$line"; rep fast "$line"
    fi
    if [ "$all" = 0 ] && [ "$(cat $R/postscored.done 2>/dev/null)" != "$clips" ]; then
      tables; echo "$clips" > $R/postscored.done
      line="t900 post: every VBench part of $clips clips scored; $($PY $D/vbsum900.py --line); sheet $S/index.html"
      say "$line"; rep scored "$line"
    fi
  fi
  if [ "$n" -gt 0 ]; then
    off=$((2 * strikes))  # lines that did not score are stepped over, so one bad clip does not hold the rest
    if [ $off -ge $n ]; then
      [ $end = 1 ] && { say "no line left that scores: going on without the rest"; break; }
      strikes=0; off=0; sleep 300
    fi
    tail -n +$((off + 1)) $LIST | head -n 2 > $LIST.now
    say "scoring $(awk '{printf "%s:%s ", $2, $3}' $LIST.now)($n line(s) left, chain ended=$end)"
    $H/fasth3-score --local --list $LIST.now; rc=$?
    left=$($PY $D/vblist900.py --count)
    if [ "$left" -lt "$n" ]; then strikes=0; else strikes=$((strikes + 1)); fi
    say "score rc=$rc, $left line(s) left, strikes $strikes"
    continue
  fi
  [ $end = 1 ] && [ -z "$cpu_pid" ] && [ "$cpu_made" = "$clips" ] && break
  sleep 60
done
if [ -n "$cpu_pid" ]; then wait $cpu_pid 2>/dev/null; fi
# the end: the CPU steps once more (each skips what it has), then the tables and the sheet
$H/fasth3-cpu $PY $D/audio900.py > $R/post/audio.log 2>&1; a=$?
$H/fasth3-cpu $PY $D/frames900.py > $R/post/frames.log 2>&1; f=$?
tables
read -r clips miss fast left <<< "$($PY $D/vblist900.py --stage)"
rc=0; [ "$a$f$v$t$h" = 00000 ] && [ "$left" = 0 ] && [ "$miss" = 0 ] || rc=1
echo "$rc $left" > $R/post.done
line="t900 post ended rc=$rc: $clips clips on disk ($miss not there), $left score line(s) left; audio rc=$a frames rc=$f vbsum rc=$v time rc=$t sheet rc=$h; $($PY $D/vbsum900.py --line); sheet $S/index.html"
say "$line"; rep end "$line"
exit $rc
