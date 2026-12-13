#!/bin/bash
# post1777.sh: FastH3 task 1777, after fin1777.sh's measure step (its rule encodes exist):
#   1. playable pairs 3 small + 2 full (left) | 2 small + 2 full (right), seeds 42-44: pair-32v22-1777-s<seed>.mp4
#   2. frame sheets per seed (sheet1777.py): rows as served, 3 + 2, 2 + 2: sheet-1777-s<seed>.png
# Both under /home/smarton/fasth3/private/eros-mystic-levers. The 3 + 2 encodes are task 1771's (ENC32) while this
# job's 3 + 2 clips equal task 1771's by frame hash (same1777.py); else pass ENC32=<another encode folder>.
# CPU only: pairs1712.sh calls fasth3-cpu itself, the sheets run through it here. Never start this under fasth3-cpu.
# POST_WAIT=1: wait first for eq1777.sh's EQ_END line (at most 5 h).
# Log /home/smarton/fasth3/data/stream-2p2/post/post.log, last line POST_END rc=<n>.
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; D=/home/smarton/fasth3/data/stream-2p2
PAIRS=/home/smarton/fasth3/private/eros-mystic-levers; E12=/home/smarton/fasth3/data/t1712/enc
ENC=$D/measures/em-b1777/frames/enc
ENC32=${ENC32:-/home/smarton/fasth3/data/stream-3p2/measures/em-b1771/frames/enc}
PIC=/home/smarton/fasth3/data/t1431/frames/ex4-first.png; LAST=/home/smarton/fasth3/data/t1431/frames/ex4-last.png
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; CPU=$P/harness/bin/fasth3-cpu
AS=em-ex4fl-10-f4-eu; A32=em-ex4fl-10-f3r2-2p; A22=em-ex4fl-10-f2r2-2p
mkdir -p $D/post $PAIRS; L=$D/post/post.log
say() { echo "[post1777] $(TZ=America/Los_Angeles date '+%H:%M:%S PST') $*" | tee -a $L; }
if [ "${POST_WAIT:-0}" = 1 ]; then   # wait for eq1777.sh's end (it follows the measure step), so the CPU batches run one at a time
  t0=$(date +%s)
  until tail -n 1 $D/eq/eq.log 2> /dev/null | grep -q 'EQ_END rc='; do
    [ $(( $(date +%s) - t0 )) -gt 18000 ] && { say "no EQ_END after 5 h"; say "POST_END rc=75"; exit 75; }
    sleep 60
  done
  [ -e $D/fin/measure.done ] || { say "no measure step: $(tail -n 1 $D/eq/eq.log | cut -c1-120)"; say "POST_END rc=75"; exit 75; }
fi
rc=0
for s in 44 42 43; do
  as=$(readlink -f $ENC/$AS-s$s.mp4); a32=$(readlink -f $ENC32/$A32-s$s.mp4); a22=$(readlink -f $ENC/$A22-s$s.mp4)
  for f in "$as" "$a32" "$a22"; do [ -s "$f" ] || { say "seed $s: missing $f"; rc=1; continue 2; }; done
  o=$PAIRS/pair-32v22-1777-s$s
  if [ ! -s $o.mp4 ]; then
    bash $P/t1712/pairs1712.sh "$(realpath -m --relative-to=$E12 $o)" "$a32" "ErosMax 3 small + 2 full seed $s" \
      "$a22" "2 small + 2 full seed $s" >> $L 2>&1 || { say "seed $s: pair failed"; rc=1; }
  fi
  o=$PAIRS/sheet-1777-s$s.png
  if [ ! -s $o ]; then
    $CPU $PY -I $P/t1777/sheet1777.py $o.tmp.png $PIC $LAST "as served 1x4=$as" "3 small + 2 full=$a32" \
      "2 small + 2 full=$a22" >> $L 2>&1 && mv $o.tmp.png $o || { say "seed $s: sheet failed"; rc=1; rm -f $o.tmp.png; }
  fi
  say "seed $s: $(ls $PAIRS/pair-32v22-1777-s$s.mp4 $PAIRS/sheet-1777-s$s.png 2>/dev/null | wc -l) of 2 files"
done
say "POST_END rc=$rc"
exit $rc
