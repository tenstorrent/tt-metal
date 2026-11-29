#!/bin/bash
S=/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad
SCRATCH_DUMP_TOPK=$S/topk_gate TT_METAL_SHM_TRACKING_DISABLED=1 LOGURU_LEVEL=ERROR $S/kvd_run_mesh.sh 8x4 gate_dump.log models/demos/deepseek_v3_d_p/tests/sparse_mla/test_sparse_mla_perf.py::test_sparse_mla_perf -k no_indexer -s --tb=line
KVD_DESIGN=3 KVD_TOPK_DIR=$S/topk_gate KVD3=K=2 $S/kvd_run_mesh.sh 8x4 gate_bench.log tests/nightly/blackhole/sdpa/test_sparse_kv_dispatch.py::test_zz_push_vs_dispatch_real_scratch -s --tb=short
