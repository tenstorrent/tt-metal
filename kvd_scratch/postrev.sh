#!/bin/bash
# after the review fixes: 8x4 torus_xy dispatch tests (parts incl. replay, compact, exact), a stage subset, and the model
S=/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad
W=/home/pjosipovic/tt-metal-worktrees/kvd-pr
T=tests/nightly/blackhole/sdpa/test_sparse_kv_dispatch.py
run() { local mesh=$1 log=$2 k=$3; shift 3
  env W=$W LOGURU_LEVEL=WARNING "$@" timeout 5400 $S/kvd_run_mesh.sh $mesh $log $T -k "$k" --tb=short > /dev/null 2>&1
  echo "== $log: $(grep -c '^PASSED' $S/$log) passed, $(grep -c '^FAILED tests' $S/$log) failed; $(grep SAFE_PYTEST_RESULT $S/$log)"
  grep "^FAILED tests" $S/$log | cut -c60-260 | head -5; }
run 8x4 pr_xy.log "torus_xy and not ablate and not real_topk and (slabs8 or compact or (exact and small))"
run stage pr_stage.log "torus_x and not torus_xy and parts and slabs8 and split_mid" KVD_MESH=4,4
P=models/demos/deepseek_v3_d_p/tests/sparse_mla/test_sparse_mla_perf.py
env W=$W TT_METAL_SHM_TRACKING_DISABLED=1 LOGURU_LEVEL=ERROR timeout 2400 $S/kvd_run_mesh.sh 8x4 pr_model.log "$P::test_sparse_mla_perf[blackhole-warm-galaxy-8x4-glm_5_3-no_indexer]" "$P::test_sparse_mla_real_data_perf[blackhole-galaxy-8x4-glm_5_3-no_indexer-L42-max-512k]" "$P::test_sparse_mla_real_data_perf[blackhole-galaxy-8x4-glm_5_3-L58-median-64k]" -s --tb=short > /dev/null 2>&1
echo "== model: $(grep -hE ' traced: ' $S/pr_model.log | sed 's/ (max.*//' | tr '\n' ';')"; grep -E "^E  " $S/pr_model.log | grep -v PerfGate | head -3
echo POSTREV_DONE
