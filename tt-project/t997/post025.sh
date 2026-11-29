#!/bin/bash
# post025.sh: the CPU steps of the Mystic 0.25 re-run (chain997m: 8 units, 20 cells, dense beside the default; clips
# in /home/smarton/fasth3/data/t979/out-land-bc83f80b9d3c), started while the chain still renders, safe to rerun.
# Files under /home/smarton/fasth3/data/t979/m025/, pictures and the page in the sheet folder's m025/ (cells025.py).
# Until the chain's end marker (chain997m.done) is there and no score line is left:
#   look    every 2 min: background rows of each cell that became whole (bgstab.py, bg/<cell>.jsonl), first-pass PSNR
#           and look images (frames979.py), the clips with the audio as served (audio979.py, best effort), the VBench
#           table (post/vbsum.txt), report and page (reportk.py with cells025: post/report.txt)
#   score   3 streams in blx04's 4 scoring places (fasth3-score --py vbbatch979.py): the three fast dimensions of
#           every clip first, then motion_smoothness of every cell's first seed, then of its second seed
# Markers in m025/post/: stage1.done once the cells of the chain's first four units (cells025.FIRST) have their fast
# rows and first-seed motion rows; all.done at the end (score lines left: "<fast> <motion 1st seed> <motion 2nd seed>").
# Exit 0 = nothing left, 1 = lines left unscored or a look step failed, 3 = gave up (14 h, or a stream scored nothing
# 40 turns in a row).
# Each cell's background rows and each scoring turn that scored a clip is reported as a result (ttp progress report),
# which keeps the task's orders (o93, o225) on time while no model run is awake.
# Launch: ttp detach post025b --idle-ok "waits on chain997m and on scoring places" -- bash tt-project/t997/post025.sh
set -uo pipefail
G=/home/smarton/fasth3/tt-metal; T=$G/tt-project/t997; D9=$G/tt-project/t979; H=$G/tt-project/harness/bin
DATA=/home/smarton/fasth3/data/t979; M=$DATA/m025; O=$DATA/out-land-bc83f80b9d3c
S=/home/smarton/fasth3/private/sol-mystic-ref-sheet/m025; PY="$G/python_env/bin/python -I"
CHAIN=${T997_POST_CHAIN:-$T/chain997m.done}
export T997_CELLS=cells025
say() { echo "[post025] $(TZ=America/Los_Angeles date '+%F %T %Z') $*"; }
result() { $H/ttp progress report result --key t997-post025 "$*" > /dev/null 2>&1 || true; }
mkdir -p $M/post $M/bg $M/vb $S/bg
END=$(($(date +%s) + 14 * 3600))
[ -d $O ] || { say "no $O: the jobs wrote nothing"; exit 1; }

look() {
  local c rc=0 n
  for c in $($PY $T/cells025.py whole); do
    [ -s $M/bg/$c.done ] && continue
    n=$(cat $M/bg/$c.fail 2> /dev/null || echo 0); [ "$n" -ge 2 ] && { rc=1; continue; }
    mkdir -p $S/bg/$c
    if $H/fasth3-cpu $G/python_env/bin/python $G/tt-project/t990/bgstab.py $O/$c $O/$c --dense-glob 'dense_s*.mp4' \
        --arm-glob 'default_s*.mp4' --cell $c --out $M/bg/$c.jsonl --viz $S/bg/$c > $M/bg/$c.log 2>&1; then
      wc -l < $M/bg/$c.jsonl > $M/bg/$c.done
      result "background rows of $c ($(cat $M/bg/$c.done) pairs)"
    else
      rc=1; echo $((n + 1)) > $M/bg/$c.fail; say "bgstab $c failed: $(tail -1 $M/bg/$c.log)"
    fi
  done
  $H/fasth3-cpu $PY $T/cells025.py frames979 > $M/post/frames.log 2>&1 || { rc=1; say "frames failed: $(tail -1 $M/post/frames.log)"; }
  $H/fasth3-cpu $PY $T/cells025.py audio979 > $M/post/audio.log 2>&1 || say "audio (best effort) rc=$?: $(tail -1 $M/post/audio.log)"
  $PY $T/cells025.py vbsum979 > $M/post/vbsum.txt.tmp 2>&1 && mv $M/post/vbsum.txt.tmp $M/post/vbsum.txt
  $PY $T/reportk.py > /dev/null 2> $M/post/report.err || { rc=1; say "report failed: $(tail -1 $M/post/report.err)"; }
  return $rc
}

stage() { # stage1.done: the first four units' cells have their fast rows and first-seed motion rows
  local a b c
  [ -s $M/post/stage1.done ] && return 0
  read -r a b c <<< "$($PY $T/cells025.py left first)"
  [ "$a" = 0 ] && [ "$b" = 0 ] || return 0
  look
  echo "$a $b $c look=$?" > $M/post/stage1.done
  say "stage 1: the first four units' cells are scored (second-seed motion rows left: $c)"
}

stream() { # one scoring place: quick rows first, 3 a turn; then motion rows, 2 a turn; vbbatch979.py skips a held or scored log
  local l=$M/vb/list.$1.txt i=0 idle=0 after=0
  while [ "$(date +%s)" -lt $END ]; do
    $PY $T/cells025.py vblist979 > $l.all 2> /dev/null
    if [ "$(grep -c . $l.all)" = 0 ]; then # nothing to score: over once the chain has ended and two listings were empty
      if [ -s $CHAIN ]; then after=$((after + 1)); [ $after -ge 2 ] && return 0; fi
      sleep 60; continue
    fi
    if grep -v motion_smoothness $l.all > $l; then
      $H/fasth3-score --py $D9/vbbatch979.py $l --max 3 > $M/vb/stream$1.$i.log 2>&1
    else # only motion_smoothness rows are left: a slow batch, it gives way to quick clips of any list
      { grep -E '_s(4243|0) motion' $l.all; grep -vE '_s(4243|0) motion' $l.all; } > $l
      FASTH3_SCORE_SLOW=1 $H/fasth3-score --py $D9/vbbatch979.py $l --max 2 > $M/vb/stream$1.$i.log 2>&1
    fi
    if grep -q ' [1-9][0-9]* clip(s) scored' $M/vb/stream$1.$i.log; then
      idle=0; result "stream $1: $(grep -o '[0-9]* clip(s) scored.*' $M/vb/stream$1.$i.log | tail -1), left $($PY $T/cells025.py left)"
    else # nothing scored: held by the other streams, or failed
      idle=$((idle + 1))
      [ $idle -lt 40 ] || { say "stream $1: 40 turns in a row scored nothing: $(tail -1 $M/vb/stream$1.$i.log)"; return 3; }
      sleep 60
    fi
    i=$((i + 1))
  done
  say "stream $1: 14 h are over"
  return 3
}

say "start: chain marker $(cat $CHAIN 2> /dev/null || echo none), whole cells $($PY $T/cells025.py whole | grep -c .), lines left $($PY $T/cells025.py left)"
stream 1 & p1=$!
sleep 20; stream 2 & p2=$!
sleep 20; stream 3 & p3=$!
while [ -n "$(jobs -rp)" ]; do
  look || true
  stage
  sleep 120
done
wait $p1; r1=$?; wait $p2; r2=$?; wait $p3; r3=$?
sleep 50 # frames979.py takes a clip once it is at rest for 45 s
look; lrc=$?
stage
left=$($PY $T/cells025.py left)
echo "$left" > $M/post/all.done
say "ended: chain marker $(cat $CHAIN 2> /dev/null || echo none), score lines left (fast, motion 1st seed, motion 2nd seed): $left, streams $r1 $r2 $r3, look rc $lrc"
[ "$r1$r2$r3" = 000 ] || exit 3
[ "$left" = "0 0 0" ] && [ $lrc = 0 ]
