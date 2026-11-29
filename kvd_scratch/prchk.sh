#!/bin/bash
S=/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad
W=/home/pjosipovic/tt-metal-worktrees/kvd-pr
for t in exact parts; do
  k="torus_xy"; [[ $t == parts ]] && k="torus_xy and replay"
  env W=$W KVD_DESIGN=3 KVD3=K=2 $S/kvd_run_mesh.sh 8x4 pr_$t.log tests/nightly/blackhole/sdpa/test_sparse_kv_dispatch.py::test_dispatch_$t -k "$k" -v --tb=short
  echo "== $t: $(grep -c '^PASSED tests' $S/pr_$t.log) passed, $(grep -c '^FAILED tests' $S/pr_$t.log) failed $(tail -1 $S/pr_$t.log)"
  grep "^FAILED tests" $S/pr_$t.log | cut -c1-200 | head -3
done
env W=$W SPARSE_MLA_KVD_SPIKE=1 SPARSE_MLA_KVD_REPLAY=1 KVD_DESIGN=3 KVD3=K=2 TT_METAL_SHM_TRACKING_DISABLED=1 LOGURU_LEVEL=ERROR \
  $S/kvd_run_mesh.sh 8x4 pr_model.log models/demos/deepseek_v3_d_p/tests/sparse_mla/test_sparse_mla_perf.py::test_sparse_mla_real_data_perf -k "L42-max-512k" -s --tb=line
echo "== PR+WTRISC defaults 8x4 L42 512K: $(grep -hE '^glm_5_3\S* sparse MLA .* traced: ' $S/pr_model.log | sed -E 's/.*(glm_5_3\S*) sparse MLA .* traced: ([0-9.]+) ms.*/\1 \2;/' | sed 's/glm_5_3-no_indexer/shared/; s/glm_5_3 /full /' | tr '\n' ' ')"
echo PRCHK_DONE
