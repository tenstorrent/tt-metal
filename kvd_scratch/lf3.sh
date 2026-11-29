#!/bin/bash
S=/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad; W=/home/pjosipovic/tt-metal-worktrees/kvd-strip
env W=$W KVD_DESIGN=3 LOGURU_LEVEL=WARNING KVD_LAYERS=62 KVD_ABLATE="$(cat $S/lf3.json)" timeout 3600 $S/kvd_run_mesh.sh 8x4 lf3.log tests/nightly/blackhole/sdpa/test_sparse_kv_dispatch.py::test_dispatch_ablate -s --tb=short > /dev/null 2>&1
grep -E "KVDA .* us|SAFE_PYTEST_RESULT|EXIT=" $S/lf3.log | cut -c80-300
rm -f $S/lf3s.dprint
env W=$W KVD_DESIGN=3 LOGURU_LEVEL=WARNING KVD_STATS=1 KVD_LAYERS=62 TT_METAL_DPRINT_CORES=all TT_METAL_DPRINT_CHIPS=0 TT_METAL_DPRINT_PREPEND_DEVICE_CORE_RISC=1 TT_METAL_DPRINT_FILE=$S/lf3s.dprint KVD_ABLATE="$(cat $S/lf3s.json)" timeout 2400 $S/kvd_run_mesh.sh 8x4 lf3s.log tests/nightly/blackhole/sdpa/test_sparse_kv_dispatch.py::test_dispatch_ablate -s --tb=short > /dev/null 2>&1
grep -E "KVDA .* us|SAFE_PYTEST_RESULT|EXIT=" $S/lf3s.log | cut -c80-300
