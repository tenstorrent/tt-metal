#!/bin/bash
# t923 (blx04 host CPU, no device; from merge790.sh): run merge923.py through fasth3-cpu (4 threads, nice 19, CPUs
# 16-23); the merged transformer lands in /home/smarton/fasth3/cache-t923/merged (62 G; the ledger entry for
# /home/smarton/fasth3/cache-t923 covers it). The fill job reads it (T923_MERGED); it is deleted once the device
# cache entry is written. A rerun with the file in place does nothing.
set -u
ROOT=/home/smarton/fasth3/tt-metal
W=/home/smarton/fasth3/data/t923/tree; B=$ROOT/tt-project/worktrees/t772
O=/home/smarton/fasth3/cache-t923/merged; mkdir -p $O
F=$O/fasth3_dense_datafree_merged.safetensors
[ ! -s $F.sha256 ] || { echo "[merge923] $F is there already"; echo MERGE923_DONE; exit 0; }
free=$(df --output=avail -BG /home | tail -1 | tr -dc 0-9)
[ "$free" -ge 500 ] || { echo "[merge923] /home has ${free} G free: not writing 62 G"; exit 5; }
source $ROOT/python_env/bin/activate
export TT_METAL_HOME=$B LD_LIBRARY_PATH=$B/build_Release/lib TT_VISIBLE_DEVICES= TTP_NO_DEVICE=1 T923_THREADS=4
cd $O
exec $ROOT/tt-project/harness/bin/fasth3-cpu python3 -I $ROOT/tt-project/t923/merge923.py $W $B/ttnn $B/tools \
  /home/smarton/models/minimax-h3 /home/smarton/models/fasth3-preview-v1-lora/dense-datafree/adapter_model.safetensors $F
