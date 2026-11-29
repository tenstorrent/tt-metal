#!/bin/bash
S=/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad
cd /home/pjosipovic/tt-metal-worktrees/kv-dispatch-glm
env -u TT_METAL_CCACHE_KERNEL_SUPPORT -u VIRTUAL_ENV -u PYTHON_ENV_DIR ./build_metal.sh --release > $S/build_fix2.log 2>&1 || { echo BUILD_FAIL; grep -m10 "error" $S/build_fix2.log; exit 1; }
echo BUILD_OK
for t in parts compact; do
  KVD_DESIGN=3 $S/kvd_run_mesh.sh 8x4 fx2_$t.log tests/nightly/blackhole/sdpa/test_sparse_kv_dispatch.py::test_dispatch_$t -v --tb=short
  echo "$t: $(grep -c '^PASSED tests' $S/fx2_$t.log) passed, $(grep -c '^FAILED tests' $S/fx2_$t.log) failed, $(grep -c '^SKIPPED' $S/fx2_$t.log) skipped $(tail -1 $S/fx2_$t.log)"
  grep "^FAILED tests" $S/fx2_$t.log | cut -c1-220 | head -5; grep -m3 "Downgrading\|status {" $S/fx2_$t.log | cut -c1-200
done
# default K (KVD3 unset) on the 32-core grid, in the model
env SPARSE_MLA_KVD_SPIKE=1 KVD_DESIGN=3 TT_METAL_SHM_TRACKING_DISABLED=1 LOGURU_LEVEL=ERROR $S/kvd_run_mesh.sh carve fx2_model.log models/demos/deepseek_v3_d_p/tests/sparse_mla/test_sparse_mla_perf.py::test_sparse_mla_real_data_perf -k "no_indexer and (L42-max-512k or L58-median-64k)" -s --tb=short
grep -E "traced: |untraced: |^(PASSED|FAILED)|TT_FATAL" $S/fx2_model.log | cut -c1-200; tail -1 $S/fx2_model.log
# the full layer (ALL on the whole chip, records with 48 planners; its pre-send replays with 4) and the shared one
env SPARSE_MLA_KVD_SPIKE=1 KVD_DESIGN=3 TT_METAL_SHM_TRACKING_DISABLED=1 LOGURU_LEVEL=ERROR SCRATCH_DUMP_OUT=$S/spike_out/fx2_gate/C $S/kvd_run_mesh.sh carve fx2_gate.log models/demos/deepseek_v3_d_p/tests/sparse_mla/test_sparse_mla_perf.py::test_sparse_mla_perf -k glm -s --tb=line
grep -E "traced: |untraced: |TT_FATAL" $S/fx2_gate.log | cut -c1-160; tail -1 $S/fx2_gate.log
