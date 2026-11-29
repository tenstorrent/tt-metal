#!/bin/bash
S=/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad
cd /home/pjosipovic/tt-metal-worktrees/kv-dispatch-glm
env -u TT_METAL_CCACHE_KERNEL_SUPPORT -u VIRTUAL_ENV -u PYTHON_ENV_DIR ./build_metal.sh --release > $S/union_build2.log 2>&1 || { echo BUILD_FAIL; grep -m8 "error" $S/union_build2.log; exit 1; }
rm -rf $S/topk_one; mkdir -p $S/topk_one; ln -sf $S/topk_dumps/topk_L42_c512000.pt $S/topk_one/
KVD_DESIGN=3 KVD_TOPK_DIR=$S/topk_one KVD3=K=2 $S/kvd_run_mesh.sh 8x4 union_bench2.log tests/nightly/blackhole/sdpa/test_sparse_kv_dispatch.py::test_zz_push_vs_dispatch_real_scratch -s --tb=short
grep "placement on" $S/union_bench2.log | sed 's/.*placement on/placement on/; s/(sparse.*//' | sort | uniq -c
