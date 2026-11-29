#!/bin/bash
# usage: split_real.sh <mesh> <tag> <splits json> <lens...>: real-data full+shared per split on one fill per case (kvd-strip)
S=/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad
mesh=$1; tag=$2; sj=$3; shift 3
P=models/demos/deepseek_v3_d_p/tests/sparse_mla/test_sparse_mla_perf.py
case $mesh in 8x4) B=galaxy-8x4;; carve) B=galaxy-4x4-subtorus;; stage) B=galaxy-4x4;; esac
ids=(); for n in "$@"; do for L in L58-median L42-max; do ids+=("$P::test_sparse_mla_real_data_perf[blackhole-$B-glm_5_3-no_indexer-$L-$n]"); done; done
t0=$(date +%s)
env W=/home/pjosipovic/tt-metal-worktrees/kvd-strip TT_METAL_SHM_TRACKING_DISABLED=1 LOGURU_LEVEL=ERROR SCRATCH_REAL_BOTH=1 SPARSE_MLA_REAL_DATA_4X4=1 SCRATCH_SPLITS=$sj ${SPLIT_REPS:+SCRATCH_SPLIT_REPS=$SPLIT_REPS} \
  timeout 3600 $S/kvd_run_mesh.sh $mesh split_${tag}.log "${ids[@]}" -s --tb=line > /dev/null 2>&1
grep -h "^SPLIT\|SAFE_PYTEST_RESULT\|Error\|FAILED" $S/split_${tag}.log | head -100
echo "== $tag $(( $(date +%s) - t0 )) s"
