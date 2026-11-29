#!/bin/bash
S=/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad
cd /home/pjosipovic/tt-metal-worktrees/kv-dispatch-glm
env -u TT_METAL_CCACHE_KERNEL_SUPPORT -u VIRTUAL_ENV -u PYTHON_ENV_DIR ./build_metal.sh --release > $S/p0_build2.log 2>&1 || { echo BUILD_FAIL; exit 1; }
SPARSE_MLA_KVD_SPIKE=1 KVD_DESIGN=3 KVD3=K=2 SCRATCH_NO_PRESEND=1 TT_METAL_SHM_TRACKING_DISABLED=1 LOGURU_LEVEL=ERROR \
  $S/kvd_run_mesh.sh 8x4 p0_l1fit.log models/demos/deepseek_v3_d_p/tests/sparse_mla/test_sparse_mla_perf.py::test_sparse_mla_perf -k "no_indexer and warm" -s --tb=line
grep -m4 "L1 fit" $S/p0_l1fit.log
