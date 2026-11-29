#!/bin/bash
S=/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad
KVD_MESH=4,4 KVD_DESIGN=3 KVD_TOPK_DIR=$S/topk_carve KVD3=K=2 $S/kvd_run_mesh.sh carve carve_bench.log tests/nightly/blackhole/sdpa/test_sparse_kv_dispatch.py::test_zz_push_vs_dispatch_real_scratch -s --tb=short
tail -1 $S/carve_bench.log; grep "PVD |" $S/carve_bench.log | cut -c1-600; grep -m5 "Error\|FAILED\|assert" $S/carve_bench.log
