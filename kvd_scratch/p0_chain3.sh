#!/bin/bash
S=/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad
cd /home/pjosipovic/tt-metal-worktrees/kv-dispatch-glm
env -u TT_METAL_CCACHE_KERNEL_SUPPORT -u VIRTUAL_ENV -u PYTHON_ENV_DIR ./build_metal.sh --release > $S/p0_build3.log 2>&1 || { echo BUILD_FAIL; tail -20 $S/p0_build3.log; exit 1; }
rm -rf $S/spike_out/c1gate2; rm -f $S/spike_c1gate2_summary.log
$S/spike_ab.sh 8x4 c1gate2 1 models/demos/deepseek_v3_d_p/tests/sparse_mla/test_sparse_mla_perf.py::test_sparse_mla_perf -k no_indexer -s --tb=line
grep -h "L1 fit" $S/spike_c1gate2_B1.log | sed 's/.*L1 fit/L1 fit/; s/(L1 base.*//' | sort | uniq -c
cut -c1-200 $S/spike_c1gate2_summary.log
/home/pjosipovic/tt-metal/python_env/bin/python3 $S/cmp_out.py $S/spike_out/c1gate2/A $S/spike_out/c1gate2/B
