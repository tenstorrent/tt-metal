#!/bin/bash
# t1843 watcher c (CPU only, nice 19, 4 threads): two hand steps that land after the run that started them.
#   1. the authors' bf16 run has forward 2 (forward01.pt): bf16 against fp32 by forward -> cmp/hand-ref-bf16-vs-fp32-f2.txt
#   2. device job dev-hifi4mid ended 0: halves of forward 1 against the authors' bf16 -> cmp/halves-f1-hifi4mid-vs-abf16.txt
# Ends when both are done or after 3 h. Log: watchc.log.
Q=/mnt/raid/smarton/fasth3-t1843; PY="$Q/venv/bin/python -I"; K=$Q/bin1843; C=$Q/cmp
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
cd $Q || exit 1
say() { echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') $*" >> $Q/watchc.log; }
END=$(($(date +%s) + 10800))
while [ "$(date +%s)" -lt $END ]; do
  if [ ! -e $C/hand-ref-bf16-vs-fp32-f2.txt ] && [ -e ref-text-s42-bf16/forward01.pt ]; then
    sleep 20 # the file may still be written
    $PY $K/cmpref1843.py ref-text-s42-fp32 ref-text-s42-bf16 > $C/.hand-ref2.txt 2> $C/hand-ref2.err
    mv $C/.hand-ref2.txt $C/hand-ref-bf16-vs-fp32-f2.txt; say "ref2 by hand: $(wc -l < $C/hand-ref-bf16-vs-fp32-f2.txt) lines"
  fi
  if [ ! -e $C/halves-f1-hifi4mid-vs-abf16.txt ] && [ "$(cat dev-hifi4mid/job.rc 2> /dev/null)" = 0 ]; then
    $PY $K/halves1843.py ref-text-s42-bf16/blocks-f1 dev-hifi4mid/blocks-f1 0,1,2,10,17,18,19,26,30,35,40,43 \
      --points dev-hifi4mid/points.json > $C/.halves-hifi4mid.txt 2> $C/halves-hifi4mid.err
    mv $C/.halves-hifi4mid.txt $C/halves-f1-hifi4mid-vs-abf16.txt; say "halves hifi4mid: $(wc -l < $C/halves-f1-hifi4mid-vs-abf16.txt) lines"
  fi
  [ -e $C/hand-ref-bf16-vs-fp32-f2.txt ] && [ -e $C/halves-f1-hifi4mid-vs-abf16.txt ] && break
  sleep 30
done
say "watcher c ends"
