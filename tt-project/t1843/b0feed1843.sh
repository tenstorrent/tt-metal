#!/bin/bash
# FastH3 task 1843: tables of the arm dev-b0feed (the authors' block input fed into our block 0, forward 1). CPU only.
# Run on the box once dev-b0feed/job.rc is there:  nice -n 19 bash bin1843/b0feed1843.sh   -> cmp/OK-b0feed
Q=/mnt/raid/smarton/fasth3-t1843; PY="$Q/venv/bin/python -I"; K=$Q/bin1843; C=$Q/cmp; D=$Q/dev-b0feed
[ -s $D/points.json ] || { echo "no points.json in $D"; exit 1; }
cd $Q || exit 1
for side in abf16:ref-text-s42-bf16 afp32:blk-text-s42-fp32; do
  tag=${side%%:*}; ref=${side#*:}; out=f1-dev-b0feed-vs-$tag.txt
  $PY $K/cmpblk1843.py $Q/$ref/blocks-f1 $D/blocks-f1 --points $D/points.json > $C/.$out 2> $C/$out.err; mv $C/.$out $C/$out
  $PY $K/rows1843.py $C/$out $C/f1-abf16-vs-afp32.txt > $C/.T-$out 2>> $C/$out.err; mv $C/.T-$out $C/T-$out
done
touch $C/OK-b0feed; echo "b0feed tables done: $(grep -c . $C/T-f1-dev-b0feed-vs-afp32.txt) lines"
