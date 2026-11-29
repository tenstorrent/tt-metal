#!/bin/bash
# the push on the dispatch's attention grid (SCRATCH_TOP_GRID=1), compared bit-exact with dispatch run d1
S=/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad
PY=/home/pjosipovic/tt-metal/python_env/bin/python3
W=/home/pjosipovic/tt-metal-worktrees/kvd-pr
P=models/demos/deepseek_v3_d_p/tests/sparse_mla/test_sparse_mla_perf.py
rm -rf $S/det_out/p2
env W=$W SPARSE_MLA_KV_DISPATCH=0 SCRATCH_TOP_GRID=1 TT_METAL_SHM_TRACKING_DISABLED=1 LOGURU_LEVEL=ERROR SCRATCH_DUMP_OUT=$S/det_out/p2 \
  timeout 3600 $S/kvd_run_mesh.sh 8x4 det_p2.log "$P::test_sparse_mla_perf[blackhole-warm-galaxy-8x4-glm_5_3-no_indexer]" "$P::test_sparse_mla_perf[blackhole-long-galaxy-8x4-glm_5_3-no_indexer]" "$P::test_sparse_mla_perf[blackhole-long-galaxy-8x4-glm_5_3]" -s --tb=line > /dev/null 2>&1
echo "p2: $(grep -h ' traced: ' $S/det_p2.log | cut -c1-90 | tr '\n' ';') $(grep SAFE_PYTEST_RESULT $S/det_p2.log)"
echo "dispatch (d1) vs push on the dispatch grid (p2):"; $PY $S/cmp_out.py $S/det_out/d1 $S/det_out/p2
echo "push (p1) vs push on the dispatch grid (p2):"; $PY $S/cmp_out.py $S/det_out/p1 $S/det_out/p2
echo DET2_DONE
