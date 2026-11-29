#!/bin/bash
S=/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad
PY=/home/pjosipovic/tt-metal/python_env/bin/python3
T=models/demos/deepseek_v3_d_p/tests/sparse_mla/test_sparse_mla_perf.py
G=models/demos/deepseek_v3_d_p/tests/sparse_mla/test_zz_glm_op_graph_scratch.py
until grep -q STAGE1_DONE $S/chain2.out; do sleep 20; done
kill 1401175 2>/dev/null; echo "chain2 stopped after stage 1"
until grep -q '^EXIT=' $S/build_strip.log; do sleep 30; done
grep '^EXIT=' $S/build_strip.log | grep -q 'EXIT=0' || { echo STRIP_BUILD_FAIL; exit 1; }
until [ -f /data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad/strip2_ready ]; do sleep 30; done
echo STRIP_BUILD_OK
for t in parts exact; do
  env W=/home/pjosipovic/tt-metal-worktrees/kvd-strip KVD_DESIGN=3 /data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad/kvd_run_mesh.sh 8x4 st_$t.log tests/nightly/blackhole/sdpa/test_sparse_kv_dispatch.py::test_dispatch_$t -k "torus_xy" -v --tb=short
  echo "== optest $t: $(grep -c '^PASSED tests' $S/st_$t.log) passed, $(grep -c '^FAILED tests' $S/st_$t.log) failed $(tail -1 $S/st_$t.log)"
  grep "^FAILED tests" $S/st_$t.log | cut -c1-200 | head -5
done
grep -q '^FAILED tests' $S/st_parts.log $S/st_exact.log && { echo OPTEST_FAIL; exit 1; }
# op graphs: before = main (push), now = stripped branch (dispatch)
for mesh in 8x4 carve; do
  k="glm_5_3 and L42-max-512k"; [[ $mesh == carve ]] && k="glm_5_3 and (L42-max-512k or (no_indexer and L42-max-256k))"
  for arm in before now; do
    case $arm in before) w=/home/pjosipovic/tt-metal-worktrees/main-base; sp=0;; now) w=/home/pjosipovic/tt-metal-worktrees/kvd-strip; sp=1;; esac
    env W=$w SPARSE_MLA_REAL_DATA_4X4=1 SPARSE_MLA_KVD_SPIKE=$sp SPARSE_MLA_KVD_REPLAY=$sp KVD_DESIGN=3 KVD3=K=2 TT_METAL_SHM_TRACKING_DISABLED=1 LOGURU_LEVEL=ERROR       OPGRAPH_OUT=$S/opgraph/$mesh/$arm $S/kvd_run_mesh.sh $mesh og_${mesh}_$arm.log $G -k "$k" -s --tb=short
    echo "== opgraph $mesh $arm $(tail -1 $S/og_${mesh}_$arm.log) $(ls $S/opgraph/$mesh/$arm 2>/dev/null | wc -l) json"
  done
done
echo OPGRAPH_DONE
run() {
  local mesh=$1 tag=$2 pairs=$3 arms=$4 k=$5; shift 5
  rm -rf $S/abm_out/$tag; rm -f $S/abm_${tag}_*
  ARMS="$arms" $S/abm2.sh $mesh $tag $pairs "$@" -k "$k" -s --tb=line
  if [[ $arms == *P* ]]; then echo "== $tag exactness P vs C:"; $PY $S/cmp_out.py $S/abm_out/$tag/P $S/abm_out/$tag/C; fi
  echo "== $tag table:"; $PY $S/abm_ratio.py $tag $pairs
}
for mesh in 8x4 carve; do run $mesh n2_$mesh 2 "M C" "glm_5_3" $T::test_sparse_mla_real_data_perf $T::test_sparse_mla_perf; done
echo CHAIN_DONE
