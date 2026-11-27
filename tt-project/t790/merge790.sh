#!/bin/bash
# t790 (blx04 host CPU, no device): run merge790.py at low priority; the merged transformer lands in
# /home/smarton/fasth3/cache-t790/merged (62 G; ledger entry 6379 covers that folder and its removal).
set -u
ROOT=/home/smarton/fasth3/tt-metal
W=$ROOT/tt-project/worktrees/t790; B=$ROOT/tt-project/worktrees/t764
O=/home/smarton/fasth3/cache-t790/merged; mkdir -p $O
use=$(df --output=pcent /home | tail -1 | tr -dc 0-9)
[ "$use" -le 84 ] || { echo "[merge790] /home at ${use}%: not writing 62 G"; exit 5; }
source $ROOT/python_env/bin/activate
export TT_METAL_HOME=$B LD_LIBRARY_PATH=$B/build_Release/lib TT_VISIBLE_DEVICES= TTP_NO_DEVICE=1 T790_THREADS=8
cd $O
exec nice -n 19 python3 -I $ROOT/tt-project/t790/merge790.py $W $B/ttnn $B/tools /home/smarton/models/minimax-h3 \
  /home/smarton/models/fasth3-preview-v1-lora/dense-datafree/adapter_model.safetensors $O/fasth3_dense_datafree_merged.safetensors
