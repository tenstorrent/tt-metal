#!/bin/bash
# Wait for the after-run scoring to finish (VBench would pollute the memory readings),
# then rerun the whole 7-case campaign with memprobe.py sampling once a second.
# Same flags as the before and after runs: per-case reset, --keep-going, REF2VA_PRESET_DEFAULTS=1.
# No scoring in this run.
while ps -eo args | grep -q "[r]un_matrix.py score"; do sleep 30; done

cd "${TT_METAL_HOME:-$HOME/tt-metal}" || exit 1
source python_env/bin/activate
export HF_HOME=/mnt/weka/model-weights/video/huggingface HF_HUB_OFFLINE=1 TT_DIT_CACHE_DIR=$HOME/.cache/tt-dit
export MINIMAX_H3_MODEL_PATH=/mnt/weka/model-weights/video/MiniMaxAI/MiniMax-H3
export REF2VA_VIDEO_FILE=$HOME/ref5s.mp4 REF2VA_PRESET_DEFAULTS=1

OUT=$HOME/dit-perf-runs/$(hostname)-memprobe-$(date +%m%d)
mkdir -p "$OUT"
echo "$OUT" > $HOME/dit-perf-runs/CURRENT_OUT_MEMPROBE
{ date -Is; free -b; lsmem; grep -E "MemTotal|HugePages_Total|Hugetlb" /proc/meminfo; uname -r; } > "$OUT/host_memory.txt" 2>&1

python3 -I "$(dirname "$(readlink -f "$0")")/memprobe.py "$OUT" "$OUT/memprobe.csv" &
SAMPLER=$!
python handoff/dit-perf/run_matrix.py run --out "$OUT" --keep-going > "$OUT.log" 2>&1
kill $SAMPLER
python3 -I "$(dirname "$(readlink -f "$0")")/memprobe_summary.py "$OUT/memprobe.csv" > "$OUT/memprobe_summary.json"
echo done > "$OUT/DONE"
