#!/bin/bash
# determinism on kvd-pr: the GLM shared layer (gate cases, 8x4) with the dispatch twice and with the push once; outputs
# compared bit-exact (dispatch vs dispatch, dispatch vs push)
S=/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad
PY=/home/pjosipovic/tt-metal/python_env/bin/python3
W=/home/pjosipovic/tt-metal-worktrees/kvd-pr
P=models/demos/deepseek_v3_d_p/tests/sparse_mla/test_sparse_mla_perf.py
rm -rf $S/det_out
for run in d1 d2 p1; do
  kvd=1; [[ $run == p1 ]] && kvd=0
  env W=$W SPARSE_MLA_KV_DISPATCH=$kvd TT_METAL_SHM_TRACKING_DISABLED=1 LOGURU_LEVEL=ERROR SCRATCH_DUMP_OUT=$S/det_out/$run \
    timeout 3600 $S/kvd_run_mesh.sh 8x4 det_$run.log "$P::test_sparse_mla_perf[blackhole-warm-galaxy-8x4-glm_5_3-no_indexer]" "$P::test_sparse_mla_perf[blackhole-long-galaxy-8x4-glm_5_3-no_indexer]" "$P::test_sparse_mla_perf[blackhole-long-galaxy-8x4-glm_5_3]" -s --tb=line > /dev/null 2>&1
  echo "$run: $(grep -h ' traced: ' $S/det_$run.log | cut -c1-90 | tr '\n' ';') $(grep SAFE_PYTEST_RESULT $S/det_$run.log)"
done
echo "dispatch run 1 vs run 2:"; $PY $S/cmp_out.py $S/det_out/d1 $S/det_out/d2
echo "dispatch vs push:"; $PY $S/cmp_out.py $S/det_out/d1 $S/det_out/p1
echo DET_DONE
