#!/bin/bash
# t1815 post: the model-free reads of the 12 timed clips, on yyz2-d30u08's host CPUs at nice 19 (PyAV; the box has no
# ffmpeg binary), each step under the box's cpu-only lock, behind the lane's READY / HOLD check. Nothing is read on the
# project host. Steps, each kept by a marker in $C so a restart goes on where it stopped:
#   put    read1815.py, enc1781a.py (task 1781's, unchanged), bgstab.py (task 990's, unchanged), the pair lists and two
#          of task 1801's crf-23 clips with recorded figures (the check of the reader) into $X/post/
#   check  read1815.py check on those two clips; the script stops (exit 6) unless the recorded figures come back
#   enc    crf-23 copies of the 12 exports (enc1781a.py) into $X/enc23
#   reads  read1815.py reads -> $X/rows/reads.json   pairs  read1815.py pairs -> $X/pairs
#   bg     bgstab.py twin (dense side) against arm -> $X/rows/bg.jsonl
#   fetch  $X/rows, $X/pairs, $X/enc23 -> $D
# The box is FastH3's until 20:45 PST 12-13: no step starts after 20:35 PST. Last line: POST1815 DONE rc=<n>.
set -u
R=/home/smarton/fasth3/tt-metal; P=$R/tt-project; K=$P/t1815
D=/home/smarton/fasth3/data/flash-4step-twothirds; C=$D/post; LOG=$C/post.log; ST=$D/stage/post
BOX=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08; X=$T/t1815; LT=t1815-served
END=1797222900   # 20:35 PST 12-13
V=/home/smarton/fasth3/data/flash-4step/enc23
VE=t1801e-served-ex4s-n243-f4-e-s42-d3-crf23.mp4; VT=t1801t-served-st1s-n243-f4-t-s42-d3-crf23.mp4
SSH="ssh -n -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30 -o ServerAliveCountMax=4"
RSH="ssh -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30 -o ServerAliveCountMax=4"
RS=(nice -n 19 rsync -a --partial --timeout=120 --rsync-path="nice -n 19 ionice -c3 rsync" -e "$RSH")
PYB="nice -n 19 ionice -c3 $T/venv/bin/python -I"
cd $R || exit 2
mkdir -p $C $ST/val $D/rows-box $D/pairs $D/enc23 || exit 2
now(){ TZ=America/Los_Angeles date '+%H:%M:%S PST'; }
say(){ echo "$(now) $*" | tee -a $LOG; }
fin(){ say "POST1815 DONE rc=$1${2:+ ($2)}"; exit $1; }
intime(){ [ "$(date +%s)" -lt $END ] || fin 7 "past 20:35 PST: the box goes back at 20:45 PST; step $1 not started"; }
box(){ # box <step> <command on the box>: one hold of the cpu-only lock; busy or lane not ready (75), ssh down (255): again
  local n=0 rc
  while [ $n -lt 8 ]; do intime $1
    ttp lock --cpu --timeout 900 $BOX -- $SSH $BOX "[ -e $T/READY ] && [ ! -e $T/HOLD ] || exit 75; $2" >> $C/$1.log 2>&1; rc=$?
    case $rc in 75|255) n=$((n+1)); sleep 30 ;; *) return $rc ;; esac
  done
  return $rc
}
toks(){ local k s r; for k in st1s-n243-f4-t ex4s-n243-f4-e; do for s in 42 43 44; do for r in "" -r; do echo -n "${3:-}$k-s$s-d3$r$1"; done; done; done; }
say "post1815 starts (pid $$)"
if [ ! -e $C/PUT ]; then intime put
  cp $K/read1815.py $P/worktrees/t1781/tt-project/t1781/enc1781a.py $P/t990/bgstab.py $ST/ && cp $V/$VE $V/$VT $ST/val/ || fin 2 "a kit file is missing"
  : > $ST/bg.pairs; : > $ST/bg-y.pairs
  for k in st1s-n243-f4-t ex4s-n243-f4-e; do for s in 42 43 44; do t=$k-s$s-d3
    echo "$t-r $X/out/$LT/$LT-$t.mp4 $X/out/$LT/$LT-$t-r.mp4" >> $ST/bg.pairs
    echo "$t-r $X/out/$LT/frames/$LT-$t.yuv $X/out/$LT/frames/$LT-$t-r.yuv" >> $ST/bg-y.pairs
  done; done
  n=0; until ttp lock --cpu --timeout 900 $BOX -- "${RS[@]}" $ST/ $BOX:$X/post/ >> $C/put.log 2>&1; do
    n=$((n+1)); [ $n -lt 6 ] || fin 3 "the kit could not be copied to $BOX (see $C/put.log)"; intime put; sleep 30; done
  now > $C/PUT; say "kit on $BOX:$X/post"
fi
if [ ! -e $C/CHECK ]; then
  box check "mkdir -p $X/rows $X/pairs $X/enc23 && timeout 300 $PYB $X/post/read1815.py check $X/rows/check.json fine=$X/post/val/$VE flt=$X/post/val/$VT"
  rc=$?; line=$(grep -a '^CHECK1815 ' $C/check.log | tail -n 1); say "check rc $rc: ${line:0:400}"
  [ $rc -eq 0 ] || fin 4 "the reader's check did not run (see $C/check.log)"
  echo "${line#CHECK1815 }" > $C/check.json
  python3 -I - $C/check.json <<'PY' >> $LOG 2>&1 || fin 6 "the reader does not give the recorded figures: adjust read1815.py, then start again"
import json, sys
c = json.load(open(sys.argv[1]))
f, o = c["fine_gray"], c["flt_own"]
ok = abs(f[0] - 0.0685) <= 0.002 and abs(f[1] - 0.0959) <= 0.002 and abs(o - 0.030969) <= 0.001
print("check: fine_gray", f, "recorded [0.0685, 0.0959]; flt_own", o, "recorded 0.030969;", "same" if ok else "DIFFERENT")
sys.exit(0 if ok else 1)
PY
  now > $C/CHECK
fi
if [ ! -e $C/ENC ]; then n=0
  while [ $n -lt 3 ]; do
    box enc "timeout 420 $PYB $X/post/enc1781a.py $X/enc23 $X/out/$LT $LT $(toks , | sed 's/,$//')"; rc=$?
    [ $rc -eq 0 ] && break; n=$((n+1)); done
  [ $rc -eq 0 ] || fin 4 "crf-23 copies failed, rc $rc (see $C/enc.log)"
  now > $C/ENC; say "crf-23 copies: $(grep -ac '^ENC ' $C/enc.log) ENC lines"
fi
if [ ! -e $C/READS ]; then n=0
  while [ $n -lt 4 ]; do
    box reads "timeout 560 $PYB $X/post/read1815.py reads $X/rows/reads.json $X/out/$LT $X/enc23 $LT $T/in/frames/ex4-first.png"; rc=$?
    grep -aq '^READS1815 DONE 6' $C/reads.log && break; n=$((n+1)); done
  grep -aq '^READS1815 DONE 6' $C/reads.log || fin 4 "reads did not finish, rc $rc (see $C/reads.log)"
  now > $C/READS; say "reads done"
fi
if [ ! -e $C/PAIRS ]; then
  box pairs "timeout 400 $PYB $X/post/read1815.py pairs $X/pairs $X/out/$LT $LT"; rc=$?
  grep -aq '^PAIRS1815 DONE' $C/pairs.log && now > $C/PAIRS || say "pairs did not finish, rc $rc (see $C/pairs.log)"
fi
fetch(){ ttp lock --cpu --timeout 900 $BOX -- "${RS[@]}" $BOX:$X/rows/ $D/rows-box/ >> $C/fetch.log 2>&1 &&
  ttp lock --cpu --timeout 900 $BOX -- "${RS[@]}" $BOX:$X/pairs/ $D/pairs/ >> $C/fetch.log 2>&1 &&
  ttp lock --cpu --timeout 900 $BOX -- "${RS[@]}" $BOX:$X/enc23/ $D/enc23/ >> $C/fetch.log 2>&1; }
intime fetch; fetch && now > $C/FETCH1 && say "rows, pairs and crf-23 copies here"
if [ ! -e $C/BG ]; then n=0
  # bgstab reads grey from the export through cv2 where cv2 opens it (as task 1801 read it), else the lossless Y plane
  bgc="if $PYB -c \"import cv2,sys; sys.exit(0 if cv2.VideoCapture('$X/out/$LT/$LT-st1s-n243-f4-t-s42-d3.mp4').read()[0] else 1)\"; then echo BGREAD cv2; timeout 540 $PYB $X/post/bgstab.py --pairs $X/post/bg.pairs --out $X/rows/bg.jsonl; else echo BGREAD yplane; timeout 540 $PYB $X/post/bgstab.py --yplane --size 1344x768 --pairs $X/post/bg-y.pairs --out $X/rows/bg.jsonl; fi; echo BGROWS \$(wc -l < $X/rows/bg.jsonl)"
  while [ $n -lt 4 ]; do box bg "$bgc"; rc=$?
    grep -aq '^BGROWS 6' $C/bg.log && break; n=$((n+1)); done
  grep -aq '^BGROWS 6' $C/bg.log && now > $C/BG || say "background rows did not finish, rc $rc (see $C/bg.log)"
  fetch && now > $C/FETCH2
fi
[ -e $C/READS ] && [ -e $C/FETCH1 ] || fin 5 "reads or their fetch are not here"
fin 0
