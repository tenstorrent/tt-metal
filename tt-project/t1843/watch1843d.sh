#!/bin/bash
# t1843 watcher d (CPU only, nice 19, 4 threads): once device job dev-hifi4mid has ended (job.rc is there, 0 or 7), its
# halves of forward 1 against the authors' bf16 and its block table against the authors' fp32. Ends after 2 h. Log: watchd.log.
Q=/mnt/raid/smarton/fasth3-t1843; PY="$Q/venv/bin/python -I"; K=$Q/bin1843; C=$Q/cmp; cd $Q || exit 1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
say() { echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') $*" >> $Q/watchd.log; }
END=$(($(date +%s) + 7200)); S=0,1,2,10,17,18,19,26,30,35,40,43; A=dev-hifi4mid
while [ ! -e $A/job.rc ]; do [ "$(date +%s)" -lt $END ] || { say "no job.rc in 2 h"; exit 0; }; sleep 30; done
sleep 5; say "job.rc $(cat $A/job.rc)"
$PY $K/halves1843.py ref-text-s42-bf16/blocks-f1 $A/blocks-f1 $S --points $A/points.json > $C/.halves-d.txt 2> $C/halves-d.err &&
  mv $C/.halves-d.txt $C/halves-f1-hifi4mid-d-vs-abf16.txt
$PY $K/cmpblk1843.py blk-text-s42-fp32/blocks-f1 $A/blocks-f1 --points $A/points.json > $C/.f1-d.txt 2> $C/f1-$A-vs-afp32.err &&
  mv $C/.f1-d.txt $C/f1-$A-vs-afp32.txt
$PY $K/rows1843.py $C/f1-$A-vs-afp32.txt $C/f1-abf16-vs-afp32.txt > $C/.T-d.txt 2> $C/T-d.err && mv $C/.T-d.txt $C/T-f1-$A-vs-afp32.txt
touch $C/OK-hifi4mid; say "watcher d ends"
