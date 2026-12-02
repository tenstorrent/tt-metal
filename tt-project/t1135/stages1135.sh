#!/bin/bash
# Task 1135: stages1135.sh <stage>:<kind> ...  (stages: measure, hash, cache; kinds: hyperflow, lightx2v)
# The stages of run1135.sh in any order, each followed by the table. One heavy process at a time, nice 19, cores
# 56-59. A stage whose output is complete is skipped, so a rerun resumes.
set -u
T=/home/smarton/fasth3/tt-metal/tt-project/t1135
TREE=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1135
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
D=/home/smarton/fasth3/data/t1135
OUT=/home/smarton/fasth3/private/adapter-merge
BASE=/home/smarton/models/minimax-h3/transformer
declare -A FILE=(
    [hyperflow]=/home/smarton/models/lightx2v-h3-turbo/minimax_h3_hyperflow_8step_v1.0.safetensors
    [lightx2v]=/home/smarton/models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors
)
# device weight caches the cache stage reads (read only): the one serving loads from and task 1124's
LEAF=TP4_0_SP8_1_mesh4x8_bf16
declare -A NAME=(
    [hyperflow]=transformer_resident_adaln_minimax_h3_hyperflow_8step_v1.0_9297f4505bfd_x1.0
    [lightx2v]=transformer_resident_adaln_minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16_97b775707bb5_x1.0
)
KEEP=token_refiner.refiner_blocks.0.attn.to_out.0.weight,transformer_blocks.0.attn.to_out.0.weight,transformer_blocks.24.attn.to_q.weight,transformer_blocks.24.attn.to_k.weight,transformer_blocks.24.attn.to_v.weight,transformer_blocks.49.attn.to_out.0.weight,transformer_blocks.49.ff.net.2.weight,transformer_blocks.12.ff.net.0.proj.weight
run() { nice -n 19 taskset -c 56-59 env MERGE1135_THREADS=4 "$@"; }
merge() {  # merge <mode> <kind>
    local out="$D/$1-$2.jsonl"
    if [ -s "$out" ] && tail -n 1 "$out" | grep -q '"summary": true'; then echo "have $out"; return 0; fi
    echo "$(date '+%H:%M:%S %Z') start $1 $2"
    run env MERGE1135_KEEP="$KEEP" "$PY" -I "$T/merge1135.py" "$1" "$TREE" "$2" "${FILE[$2]}" "$BASE" "$out.part" 2>&1 \
        | grep -vE '^\s*$|ttnn.CONFIG|Config\{' || true
    tail -n 1 "$out.part" | grep -q '"summary": true' || { echo "FAILED $1 $2"; return 1; }
    [ -d "$out.part.keep" ] && { rm -rf "$out.keep"; mv "$out.part.keep" "$out.keep"; }
    mv "$out.part" "$out"
    echo "$(date '+%H:%M:%S %Z') done $1 $2"
}
cache() {  # cache <kind>: the kept weights of the second load against each device weight cache that exists
    local kind=$1 where dir
    for where in serving:/home/sulphur/tt_dit_cache/minimax-h3/minimax-h3 t1124:/home/smarton/fasth3/data/t1124/dit_cache/minimax-h3; do
        dir="${where#*:}/${NAME[$kind]}/$LEAF"
        [ -d "$dir" ] || { echo "no cache at $dir"; continue; }
        echo "$(date '+%H:%M:%S %Z') cache $kind ${where%%:*}"
        run "$PY" -I "$T/cache1135.py" "$D/hash-$kind.jsonl.keep" "$dir" "$D/cache-$kind-${where%%:*}.json.part" \
            && mv "$D/cache-$kind-${where%%:*}.json.part" "$D/cache-$kind-${where%%:*}.json" || { echo "FAILED cache $kind"; return 1; }
    done
}
table() { TZ=America/Los_Angeles run "$PY" -I "$T/table1135.py" "$D" "$OUT" || echo "table failed"; }
rc=0
for item in "$@"; do
    case "${item%%:*}" in
        measure|hash) merge "${item%%:*}" "${item#*:}" || rc=1 ;;
        cache) cache "${item#*:}" || rc=1 ;;
        *) echo "unknown stage $item"; rc=2 ;;
    esac
    table
done
echo "stages1135 ends rc=$rc"
exit $rc
