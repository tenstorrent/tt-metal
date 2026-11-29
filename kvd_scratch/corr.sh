#!/bin/bash
# 1b correctness on kvd-pr: 8x4 every case on torus_xy, a subset on the other fabrics; 4x4 carve and stage
S=/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad
W=/home/pjosipovic/tt-metal-worktrees/kvd-pr
T=tests/nightly/blackhole/sdpa/test_sparse_kv_dispatch.py
run() {  # mesh log kexpr [env...]
  local mesh=$1 log=$2 k=$3; shift 3
  env W=$W LOGURU_LEVEL=WARNING "$@" timeout 5400 $S/kvd_run_mesh.sh $mesh $log $T -k "$k" --tb=short > /dev/null 2>&1
  echo "== $log: $(grep -c '^PASSED' $S/$log) passed, $(grep -c '^FAILED' $S/$log) failed, $(grep -c '^SKIPPED' $S/$log) skipped; $(grep SAFE_PYTEST_RESULT $S/$log)"
  grep "^FAILED" $S/$log | cut -c1-220 | head -5
}
run 8x4 k_xy.log "torus_xy and not ablate and not real_topk"
run 8x4 k_oth.log "not torus_xy and not ablate and not real_topk and ((exact and small and fp8) or (parts and slabs8 and split_mid and (no_replay or replay_model)) or (compact and split_mid and replay))"
run carve k_carve.log "torus_xy and ((parts and slabs8) or compact)" KVD_MESH=4,4
run carve k_carve4.log "torus_xy and parts and slabs4" KVD_MESH=4,4
run stage k_stage.log "torus_x and not torus_xy and ((parts and slabs8) or compact)" KVD_MESH=4,4
echo CORR_DONE
