#!/bin/bash
# Task 2073: the reader on yyz2-c31u02 (CPU only, 8 threads, nice 19). Usage: run2073.sh <out.jsonl> <label>=<file under in/> ...
R=/mnt/raid/smarton/fasth3-t1735; out=$1; shift
args=(); for a in "$@"; do args+=("${a%%=*}=$R/t2073/in/${a#*=}"); done
cd $R/t2073 && HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 nice -n 19 $R/venv/bin/python -I $R/t2073/read2073.py $R $R/t2073/in/voice.wav $R/t2073/$out "${args[@]}"
