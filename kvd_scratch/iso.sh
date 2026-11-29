#!/bin/bash
S=/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad
CFG='[{"name":"full_p48_K2","planners":48,"lanes":1,"env":{"KVD3":"K=2"}},
{"name":"top4_p24_K2","planners":24,"lanes":1,"env":{"KVD3":"K=2"},"grid_rows":[0,3]},
{"name":"top3_p12_K2","planners":12,"lanes":1,"env":{"KVD3":"K=2"},"grid_rows":[0,2]},
{"name":"top3_p20_K1","planners":20,"lanes":1,"env":{"KVD3":"K=1"},"grid_rows":[0,2]},
{"name":"top2_p8_K1","planners":8,"lanes":1,"env":{"KVD3":"K=1"},"grid_rows":[0,1]},
{"name":"top2_p4_K1","planners":4,"lanes":1,"env":{"KVD3":"K=1"},"grid_rows":[0,1]}]'
env W=/home/pjosipovic/tt-metal-worktrees/kv-dispatch-glm KVD_DESIGN=3 KVD_ABLATE="$CFG" TT_METAL_SHM_TRACKING_DISABLED=1 LOGURU_LEVEL=WARNING \
  $S/kvd_run_mesh.sh 8x4 iso1.log tests/nightly/blackhole/sdpa/test_sparse_kv_dispatch.py::test_dispatch_ablate -s --tb=short
grep -E "KVDA .* L[0-9]+: |TT_FATAL|Error" $S/iso1.log | sed 's/.*KVDA/KVDA/' | cut -c1-160
grep -m1 EXIT= $S/iso1.log
echo ISO_DONE
