#!/bin/bash
# box1840.sh [check|all]: task 1840's reads on yyz2-c21u08, CPU only (nice 19, idle io, CPUs 36-47: task 1792's render
# has 8-31), no device. Run from post1840.sh over ssh. Each step leaves log/<step>.ok and is skipped when it is there.
#   check  read1815.py check on two of task 1801's crf-23 clips with recorded figures (the check of the reader)
#   enc    crf-23 copies of the 12 row exports (enc1781a.py, task 1781's) into enc23/
#   psnr   read1840.py psnr: arm against twin on the lossless frames, per clip, plus the seed-42 repeat controls
#   reads  read1840.py reads, one process per kind and seed: flicker on both scales, luma and detail rows
#   looks  read1840.py looks: frames 8, 24, 120, 230 twin | arm | difference x 8, full frame and worst window at 2x
#   pairs  read1840.py pairs: seed 42 per kind, real-speed 2x crop pair and its difference video
#   bg     bgstab.py (task 990's): background ratio, arm against twin
# Exit 0 all steps ok, 6 a step failed, 74 the lane is closed.
set -u
T=/mnt/raid/smarton/fasth3-c21u08; Q=$T/t1840; X=$Q/post
[ -e $T/READY ] && [ ! -e $T/HOLD ] || { echo "BOX1840 the lane is closed"; exit 74; }
N19="nice -n 19 ionice -c3 $T/venv/bin/python -I"
PY="taskset -c 36-47 $N19"
# Host load: the box's limit is 48 and task 1792's render keeps about 27, so at most about 16 busy threads of ours at
# once: the steps run in phases, and each process is pinned to as many CPUs as it may have busy threads (OpenCV and
# ffmpeg size their thread pools by the CPUs they may run on; enc1781a.py's x264 has 12 threads by its recipe).
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=2
mkdir -p $X/rows $X/enc23 $X/looks $X/pairs $X/log
TX=st1s-n243-f4-t; FL=ex4s-n243-f4-e
TOK=$TX-s42-d3,$TX-s43-d3,$TX-s44-d3,$FL-s42-d3,$FL-s43-d3,$FL-s44-d3
LT=t1840p-served; LA=t1840b-served
step() { # <name> <done pattern> <command ...>: runs it unless log/<name>.ok is there
  local n=$1 pat=$2 rc; shift 2
  [ -e $X/log/$n.ok ] && return 0
  "$@" > $X/log/$n.log 2>&1; rc=$?
  [ $rc = 0 ] && grep -aq "$pat" $X/log/$n.log && touch $X/log/$n.ok
  echo "BOX1840 $n rc $rc $([ -e $X/log/$n.ok ] && echo ok || echo NOT OK): $(grep -a "$pat" $X/log/$n.log | tail -n 1 | cut -c1-300)"
}
bg() { # <a|b> <cpus>: bgstab reads grey from the export through cv2 where cv2 opens it (as tasks 1801 and 1815 read it)
  rm -f $X/rows/bg-$1.jsonl
  if $PY -c "import cv2,sys; sys.exit(0 if cv2.VideoCapture('$Q/out/$LT/$LT-$TX-s42-d3.mp4').read()[0] else 1)"; then
    echo BGREAD cv2; timeout 900 taskset -c $2 $N19 $X/bgstab.py --pairs $X/bg-$1.pairs --out $X/rows/bg-$1.jsonl
  else
    echo BGREAD yplane; timeout 900 taskset -c $2 $N19 $X/bgstab.py --yplane --size 1344x768 --pairs $X/bg-y-$1.pairs --out $X/rows/bg-$1.jsonl
  fi
  echo BGROWS $(wc -l < $X/rows/bg-$1.jsonl)
}
step check '^CHECK1815 ' timeout 300 $PY $X/read1815.py check $X/rows/check.json \
  fine=$X/val/t1801e-served-ex4s-n243-f4-e-s42-d3-crf23.mp4 flt=$X/val/t1801t-served-st1s-n243-f4-t-s42-d3-crf23.mp4
[ "${1:-all}" = check ] && { [ -e $X/log/check.ok ]; exit $(($? * 6)); }
: > $X/bg-a.pairs; : > $X/bg-b.pairs; : > $X/bg-y-a.pairs; : > $X/bg-y-b.pairs
for s in 42 43 44; do
  echo "$TX-s$s-d3 $Q/out/$LT/$LT-$TX-s$s-d3.mp4 $Q/out/$LA/$LA-$TX-s$s-d3.mp4" >> $X/bg-a.pairs
  echo "$FL-s$s-d3 $Q/out/$LT/$LT-$FL-s$s-d3.mp4 $Q/out/$LA/$LA-$FL-s$s-d3.mp4" >> $X/bg-b.pairs
  echo "$TX-s$s-d3 $Q/out/$LT/frames/$LT-$TX-s$s-d3.yuv $Q/out/$LA/frames/$LA-$TX-s$s-d3.yuv" >> $X/bg-y-a.pairs
  echo "$FL-s$s-d3 $Q/out/$LT/frames/$LT-$FL-s$s-d3.yuv $Q/out/$LA/frames/$LA-$FL-s$s-d3.yuv" >> $X/bg-y-b.pairs
done
# phase A (about 14 busy threads): crf-23 copies of the twin, PSNR, looks
step psnr '^PSNR1840 DONE' timeout 900 $PY $X/read1840.py psnr $X/rows/psnr.json $Q/out &
step looks '^LOOKS1840 DONE' timeout 600 $PY $X/read1840.py looks $X/looks $Q/out &
step enc-twin '^ENC ' timeout 420 $PY $X/enc1781a.py $X/enc23 $Q/out/$LT $LT $TOK
# phase B: crf-23 copies of the arm, the background rows of the text clips
step bg-a '^BGROWS 3' bg a 44-45 &
step enc-arm '^ENC ' timeout 420 $PY $X/enc1781a.py $X/enc23 $Q/out/$LA $LA $TOK
# phase C: the six reads (2 CPUs each), the background rows of the first + last clips
step bg-b '^BGROWS 3' bg b 46-47 &
if [ -e $X/log/enc-twin.ok ] && [ -e $X/log/enc-arm.ok ]; then
  i=0; RP=
  for k in text firstlast; do for s in 42 43 44; do
    c=$((36 + 2 * (i % 4))); i=$((i + 1))
    step reads-$k-$s '^READS1840 DONE' timeout 600 taskset -c $c-$((c + 1)) $N19 $X/read1840.py reads $X/rows/reads-$k-$s.json $Q/out $X/enc23 $T/in/frames/ex4-first.png $k $s &
    RP="$RP $!"
  done; done
  wait $RP
fi
# phase D: the real-speed crop pairs
step pairs '^PAIRS1840 DONE' timeout 500 taskset -c 40-43 $N19 $X/read1840.py pairs $X/pairs $Q/out
wait
bad=
for n in check psnr looks bg-a bg-b enc-twin enc-arm pairs reads-text-42 reads-text-43 reads-text-44 reads-firstlast-42 reads-firstlast-43 reads-firstlast-44; do
  [ -e $X/log/$n.ok ] || bad="$bad $n"
done
cat $X/rows/bg-a.jsonl $X/rows/bg-b.jsonl > $X/rows/bg.jsonl 2> /dev/null
echo "BOX1840 END$([ -z "$bad" ] && echo ' all steps ok' || echo " not ok:$bad"); load $(cut -d' ' -f1-3 /proc/loadavg)"
[ -z "$bad" ] || exit 6
