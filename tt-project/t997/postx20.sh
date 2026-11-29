#!/bin/bash
# postx20.sh: the CPU steps of the 20-seed extension (runx20.sh, chain997x20: mystic-i2v-10s-8, mystic-i2v-6s-8 and
# mystic-t2v-10s-8 on seeds 4246-4262, dense beside the default), started while the chain still renders, safe to rerun.
# Files under /home/smarton/fasth3/data/t979/x20/m025/, pictures and the page in the sheet folder's m025/x20/ (cells20.py).
#   links   the re-run's seeds 4243-4245 of the three cells (clips, audio, fast score logs) are linked in, so each
#           cell has 20 pairs and those 18 clips are not scored again
#   look    every 2 min, for each cell that became whole: background rows (bgstab.py, bg/<cell>.jsonl); then the
#           first-pass PSNR and look images (frames979.py, best effort), the VBench table (post/vbsum.txt), the
#           report and page (reportk.py with cells20: post/report.txt); once the chain has ended also the fine
#           detail per pair (soft025.py: post/soft.txt) and the blind A/B pictures (blind20.py: <sheet>/blind/,
#           key in post/blind-key.json)
#   score   3 streams in blx04's 4 scoring places (fasth3-score --py vbbatch979.py): the three fast dimensions
# The chain has ended when its marker (chain997x20.done) is there, or the render watcher's rc file ($1, default
# this launch's run folder: runx20.rc). post/all.done at the end holds the score lines left.
# Exit 0 = nothing left, 1 = lines left unscored or a look step failed, 3 = gave up (14 h, or a stream scored
# nothing 40 turns in a row).
# Launch: ttp detach postx20 --idle-ok "waits on chain997x20 and on scoring places" -- bash tt-project/t997/postx20.sh <rc file of runx20>
set -uo pipefail
G=/home/smarton/fasth3/tt-metal; T=$G/tt-project/t997; D9=$G/tt-project/t979; H=$G/tt-project/harness/bin
export T997_M_DATA=${T997_M_DATA:-/home/smarton/fasth3/data/t979/x20}
export T997_M_SHEET=${T997_M_SHEET:-/home/smarton/fasth3/private/sol-mystic-ref-sheet/m025/x20}
export T997_CELLS=cells20
OLD=/home/smarton/fasth3/data/t979; M=$T997_M_DATA/m025; O=$T997_M_DATA/out-land-bc83f80b9d3c; S=$T997_M_SHEET
PY="$G/python_env/bin/python -I"
CHAIN=${T997_X20_CHAIN:-$T/chain997x20.done}; RC=${1:-$G/tt-project/state/runs/3659/runx20.rc}
say() { echo "[postx20] $(TZ=America/Los_Angeles date '+%F %T %Z') $*"; }
result() { $H/ttp progress report result --key t997-postx20 "$*" > /dev/null 2>&1 || true; }
ended() { [ -s $CHAIN ] || [ -s $RC ]; }
mkdir -p $M/post $M/bg $M/vb $S/bg
END=$(($(date +%s) + 14 * 3600))

for c in mystic-i2v-10s-8 mystic-i2v-6s-8 mystic-t2v-10s-8; do
  mkdir -p $O/$c
  for a in dense default; do for s in 4243 4244 4245; do
    for f in $OLD/out-land-bc83f80b9d3c/$c/${a}_s$s.mp4 $OLD/out-land-bc83f80b9d3c/$c/${a}_s$s.audio.npy; do
      [ -e $f ] && [ ! -e $O/$c/$(basename $f) ] && ln -s $f $O/$c/
    done
    f=$OLD/m025/vb/${c}__${a}_s$s.fast.log
    grep -q '^VB ' $f 2> /dev/null && [ ! -e $M/vb/$(basename $f) ] && ln -s $f $M/vb/
  done; done
done

look() {
  local c rc=0 n
  for c in $($PY $T/cells20.py whole); do
    [ -s $M/bg/$c.done ] && continue
    n=$(cat $M/bg/$c.fail 2> /dev/null || echo 0); [ "$n" -ge 2 ] && { rc=1; continue; }
    mkdir -p $S/bg/$c
    if $H/fasth3-cpu $G/python_env/bin/python $G/tt-project/t990/bgstab.py $O/$c $O/$c --dense-glob 'dense_s*.mp4' \
        --arm-glob 'default_s*.mp4' --cell $c --out $M/bg/$c.jsonl --viz $S/bg/$c > $M/bg/$c.log 2>&1; then
      wc -l < $M/bg/$c.jsonl > $M/bg/$c.done
      result "20-seed extension: background rows of $c ($(cat $M/bg/$c.done) pairs)"
    else
      rc=1; echo $((n + 1)) > $M/bg/$c.fail; say "bgstab $c failed: $(tail -1 $M/bg/$c.log)"
    fi
  done
  $H/fasth3-cpu $PY $T/cells20.py frames979 > $M/post/frames.log 2>&1 || say "frames (best effort) rc=$?: $(tail -1 $M/post/frames.log)"
  if ended; then
    T997_SOFT_CLIPS=$O T997_SOFT_POST=$M/post $H/fasth3-cpu $PY $T/soft025.py > $M/post/soft.log 2>&1 || { rc=1; say "soft025 failed: $(tail -1 $M/post/soft.log)"; }
    $H/fasth3-cpu $PY $T/blind20.py > $M/post/blind.log 2>&1 || { rc=1; say "blind20 failed: $(tail -1 $M/post/blind.log)"; }
  fi
  $PY $T/cells20.py vbsum979 > $M/post/vbsum.txt.tmp 2>&1 && mv $M/post/vbsum.txt.tmp $M/post/vbsum.txt
  $PY $T/reportk.py > /dev/null 2> $M/post/report.err || { rc=1; say "report failed: $(tail -1 $M/post/report.err)"; }
  return $rc
}

stream() { # one scoring place, 3 clips a turn; vbbatch979.py skips a held or scored log
  local l=$M/vb/list.$1.txt i=0 idle=0 after=0
  while [ "$(date +%s)" -lt $END ]; do
    $PY $T/cells20.py vblist979 > $l 2> /dev/null
    if [ "$(grep -c . $l)" = 0 ]; then # nothing to score: over once the chain has ended and two listings were empty
      if ended; then after=$((after + 1)); [ $after -ge 2 ] && return 0; fi
      sleep 60; continue
    fi
    $H/fasth3-score --py $D9/vbbatch979.py $l --max 3 > $M/vb/stream$1.$i.log 2>&1
    if grep -q ' [1-9][0-9]* clip(s) scored' $M/vb/stream$1.$i.log; then
      idle=0; result "20-seed extension, stream $1: $(grep -o '[0-9]* clip(s) scored.*' $M/vb/stream$1.$i.log | tail -1), left $($PY $T/cells20.py left)"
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

say "start: chain marker $(cat $CHAIN 2> /dev/null || echo none), whole cells $($PY $T/cells20.py whole | grep -c .), lines left $($PY $T/cells20.py left)"
stream 1 & p1=$!
sleep 20; stream 2 & p2=$!
sleep 20; stream 3 & p3=$!
while [ -n "$(jobs -rp)" ]; do
  look || true
  sleep 120
done
wait $p1; r1=$?; wait $p2; r2=$?; wait $p3; r3=$?
sleep 50 # a clip counts once it is at rest for 45 s
look; lrc=$?
left=$($PY $T/cells20.py left)
echo "$left" > $M/post/all.done
say "ended: chain marker $(cat $CHAIN 2> /dev/null || echo none), score lines left: $left, streams $r1 $r2 $r3, look rc $lrc"
[ "$r1$r2$r3" = 000 ] || exit 3
[ "$left" = "0 0 0" ] && [ $lrc = 0 ]
