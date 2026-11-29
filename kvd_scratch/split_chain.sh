#!/bin/bash
S=/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad
PY=/home/pjosipovic/tt-metal/python_env/bin/python3
W=/home/pjosipovic/tt-metal-worktrees/kvd-strip
P=models/demos/deepseek_v3_d_p/tests/sparse_mla/test_sparse_mla_perf.py
T=tests/nightly/blackhole/sdpa/test_sparse_kv_dispatch.py
rm -rf $S/det_out/s1
env W=$W TT_METAL_SHM_TRACKING_DISABLED=1 LOGURU_LEVEL=ERROR SCRATCH_DUMP_OUT=$S/det_out/s1 \
  timeout 3600 $S/kvd_run_mesh.sh 8x4 det_s1.log "$P::test_sparse_mla_perf[blackhole-warm-galaxy-8x4-glm_5_3-no_indexer]" "$P::test_sparse_mla_perf[blackhole-long-galaxy-8x4-glm_5_3-no_indexer]" "$P::test_sparse_mla_perf[blackhole-long-galaxy-8x4-glm_5_3]" -s --tb=line > /dev/null 2>&1
echo "s1: $(grep SAFE_PYTEST_RESULT $S/det_s1.log)"
echo "new split (s1) vs push (p1):"; $PY $S/cmp_out.py $S/det_out/p1 $S/det_out/s1
echo "new split (s1) vs dispatch top3 (d1):"; $PY $S/cmp_out.py $S/det_out/d1 $S/det_out/s1
env W=$W LOGURU_LEVEL=WARNING timeout 3600 $S/kvd_run_mesh.sh 8x4 k_split.log $T -k "parts and slabs8 and (replay_model or no_replay)" --tb=short > /dev/null 2>&1
echo "== k_split: $(grep -c '^PASSED' $S/k_split.log) passed, $(grep -c '^FAILED' $S/k_split.log) failed; $(grep SAFE_PYTEST_RESULT $S/k_split.log)"
for m in 8x4 carve stage; do NEW_W=$W RAW=ab_split_raw.csv OUT=ab_split.csv $S/ab2.sh $m sp_$m all; done
echo SPLIT_CHAIN_DONE
