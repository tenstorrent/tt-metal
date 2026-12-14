#!/bin/bash
# t1843: forward-2 hand compare limited to block outputs (CPU only, nice 19, 4 threads; ends by itself in minutes).
Q=/mnt/raid/smarton/fasth3-t1843; PY="$Q/venv/bin/python -I"; K=$Q/bin1843; C=$Q/cmp; cd $Q || exit 1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
F="packed|proj_in|context_embedder|token_refiner|temb|block[0-9]+\$|norm_out|proj_out"
$PY $K/cmpblk1843.py blk-text-s42-fp32/blocks-f2 dev-blocks/blocks-f2 --points dev-blocks/points.json > $C/.hand-f2-dev-vs-afp32.txt 2> $C/hand-f2-dev-vs-afp32.err && mv $C/.hand-f2-dev-vs-afp32.txt $C/hand-f2-dev-vs-afp32.txt
$PY $K/cmpblk1843.py blk-text-s42-fp32/blocks-f2 ref-text-s42-bf16/blocks-f2 --only "$F" > $C/.hand-f2-abf16-vs-afp32.txt 2> $C/hand-f2-abf16-vs-afp32.err && mv $C/.hand-f2-abf16-vs-afp32.txt $C/hand-f2-abf16-vs-afp32.txt
$PY $K/rows1843.py $C/hand-f2-dev-vs-afp32.txt $C/hand-f2-abf16-vs-afp32.txt > $C/.T-hand-f2 2> $C/T-hand-f2.err && mv $C/.T-hand-f2 $C/T-hand-f2-dev-vs-afp32.txt
$PY $K/rows1843.py $C/hand-f2-abf16-vs-afp32.txt > $C/.T-hand-f2y 2>> $C/T-hand-f2.err && mv $C/.T-hand-f2y $C/T-hand-f2-abf16-vs-afp32.txt
touch $C/OK-hand-f2
