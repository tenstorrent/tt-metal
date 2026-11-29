#!/bin/bash
S=/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad; W=/home/pjosipovic/tt-metal-worktrees/kvd-strip
for n in leaf base; do
rm -f $S/lfs_$n.dprint
env W=$W KVD_DESIGN=3 LOGURU_LEVEL=WARNING KVD_STATS=1 KVD_LAYERS=62 TT_METAL_DPRINT_CORES=all TT_METAL_DPRINT_CHIPS=0 TT_METAL_DPRINT_PREPEND_DEVICE_CORE_RISC=1 TT_METAL_DPRINT_FILE=$S/lfs_$n.dprint KVD_ABLATE="$(cat $S/lfs_$n.json)" timeout 2400 $S/kvd_run_mesh.sh 8x4 lfs_$n.log tests/nightly/blackhole/sdpa/test_sparse_kv_dispatch.py::test_dispatch_ablate -s --tb=short > /dev/null 2>&1
grep -E "KVDA .* us|SAFE_PYTEST_RESULT|EXIT=|too large" $S/lfs_$n.log | cut -c80-300
done
