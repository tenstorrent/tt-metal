#!/bin/bash
# selftest1524.sh: the CPU start proof of task 1524's three job commands (no device opened, nothing submitted).
# Run: tt-project/harness/bin/fasth3-cpu bash tt-project/t1524/selftest1524.sh
# For each job: run1524.sh <job> check (inputs), T1524_COLLECT=1 run1524.sh <job> 570 (pytest collects the driver in the
# job's own environment), then selftest1524.py (the driver's _run on stand-ins) in that environment with the job's switches.
set -euo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1524; D=$P/t1524
B=$P/worktrees/t1140-land; W=$R/tree-bb3645e89ac9
T=$R/tmp/selftest; rm -rf "$T"; mkdir -p "$T"
for j in j1 j2 j3; do
  bash "$D/run1524.sh" $j check
  T1524_COLLECT=1 bash "$D/run1524.sh" $j 570 | tail -2
  (
    source /home/smarton/fasth3/tt-metal/python_env/bin/activate
    export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
    export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1 TT_METAL_CACHE=$R/jit
    for v in $(env | sed -n -E 's/^((H3_|MINIMAX_H3_|TT_DIT_|LTX_EXPORT_)[A-Za-z0-9_]*)=.*/\1/p'); do unset "$v"; done
    export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 TT_DIT_CACHE_DIR=$R/dit_cache MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 \
      MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 MINIMAX_H3_PROMPT_REUSE=0 MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0
    [ $j != j3 ] || export MINIMAX_H3_DIT_FSDP=1
    export T1524_JOB=$j T1524_ROOT=$T/unused T1524_SHA=selftest T1524_SELFTEST_DIR=$T OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
    cd "$T" && python "$D/selftest1524.py" "$D/drive_t1524.py" "$D/read1524.py"
  )
done
rm -rf "$T"
echo "SELFTEST1524 all three jobs ok"
