#!/bin/bash
S=/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad
PY=/home/pjosipovic/tt-metal/python_env/bin/python3
T=models/demos/deepseek_v3_d_p/tests/sparse_mla/test_sparse_mla_perf.py
run() {  # run <mesh> <tag> <pairs> <arms> <-k expr> [tests...]
  local mesh=$1 tag=$2 pairs=$3 arms=$4 k=$5; shift 5
  rm -rf $S/abm_out/$tag; rm -f $S/abm_${tag}_*
  ARMS="$arms" $S/abm.sh $mesh $tag $pairs "$@" -k "$k" -s --tb=line
  if [[ $arms == *P* ]]; then echo "== $tag exactness P vs C:"; $PY $S/cmp_out.py $S/abm_out/$tag/P $S/abm_out/$tag/C; fi
  echo "== $tag table (variant|case|mode|main push|dispatch|ratio|n):"; $PY $S/abm_ratio.py $tag $pairs
}
# 1. op sanity (replay parts, torus XY)
KVD_DESIGN=3 $S/kvd_run_mesh.sh 8x4 nar_parts.log tests/nightly/blackhole/sdpa/test_sparse_kv_dispatch.py::test_dispatch_parts -k "torus_xy and replay" -v --tb=short
echo "parts: $(grep -c '^PASSED tests' $S/nar_parts.log) passed, $(grep -c '^FAILED tests' $S/nar_parts.log) failed $(tail -1 $S/nar_parts.log)"
# 2. L42 256K / 512K shared layer, 8x4 then carve
for mesh in 8x4 carve; do run $mesh n1_$mesh 1 "M C P" "no_indexer and L42 and (256k or 512k)" $T::test_sparse_mla_real_data_perf; done
echo STAGE1_DONE
# 3. every shared-layer case (real + gate), 2 pairs
for mesh in 8x4 carve; do run $mesh n2_$mesh 2 "M C" "no_indexer" $T::test_sparse_mla_real_data_perf $T::test_sparse_mla_perf; done
echo STAGE2_DONE
# 4. full (indexer) layer, real + gate, 2 pairs
for mesh in 8x4 carve; do run $mesh n3_$mesh 2 "M C" "glm_5_3 and not no_indexer" $T::test_sparse_mla_real_data_perf $T::test_sparse_mla_perf; done
echo CHAIN_DONE
