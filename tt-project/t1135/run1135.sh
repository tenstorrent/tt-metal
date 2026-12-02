#!/bin/bash
# Record of the first run; superseded by stages1135.sh beside it.
# Task 1135, step 1: measure both adapters' merges (CPU only), then load each a second time.
# One heavy process at a time, nice 19, on cores 56-59 (task 1124's renders hold 28-31 and 60-63).
set -u
T=/home/smarton/fasth3/tt-metal/tt-project/t1135
TREE=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1135
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
D=/home/smarton/fasth3/data/t1135
OUT=/home/smarton/fasth3/private/adapter-merge
BASE=/home/smarton/models/minimax-h3/transformer
HF=/home/smarton/models/lightx2v-h3-turbo/minimax_h3_hyperflow_8step_v1.0.safetensors
LX=/home/smarton/models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors
KEEP=token_refiner.refiner_blocks.0.attn.to_out.0.weight,transformer_blocks.0.attn.to_out.0.weight,transformer_blocks.24.attn.to_q.weight,transformer_blocks.24.attn.to_k.weight,transformer_blocks.24.attn.to_v.weight,transformer_blocks.49.attn.to_out.0.weight,transformer_blocks.49.ff.net.2.weight,transformer_blocks.12.ff.net.0.proj.weight
run() { nice -n 19 taskset -c 56-59 env MERGE1135_THREADS=4 "$@"; }
stage() {  # stage <mode> <kind> <adapter>: skipped when its output is complete (a rerun resumes)
    local out="$D/$1-$2.jsonl"
    if [ -s "$out" ] && tail -n 1 "$out" | grep -q '"summary": true'; then echo "have $out"; return 0; fi
    echo "$(date '+%H:%M:%S %Z') start $1 $2"
    run env MERGE1135_KEEP="$KEEP" "$PY" -I "$T/merge1135.py" "$1" "$TREE" "$2" "$3" "$BASE" "$out.part" 2>&1 \
        | grep -vE '^\s*$|ttnn.CONFIG|Config\{' || true
    tail -n 1 "$out.part" | grep -q '"summary": true' || { echo "FAILED $1 $2"; return 1; }
    [ -d "$out.part.keep" ] && { rm -rf "$out.keep"; mv "$out.part.keep" "$out.keep"; }
    mv "$out.part" "$out"
    echo "$(date '+%H:%M:%S %Z') done $1 $2"
}
table() { run "$PY" -I "$T/table1135.py" "$D" "$OUT" || echo "table failed"; }
rc=0
stage measure hyperflow "$HF" || rc=1; table
stage measure lightx2v "$LX" || rc=1; table
stage hash hyperflow "$HF" || rc=1; table
stage hash lightx2v "$LX" || rc=1; table
echo "run1135 ends rc=$rc"
exit $rc
