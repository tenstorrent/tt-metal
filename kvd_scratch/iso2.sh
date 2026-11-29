#!/bin/bash
# Isolated op on the top rows with two planners per core (KVD3 PPC=2), kvd-strip build.
S=/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad
CFG='[{"name":"full_p48","planners":48,"lanes":1,"env":{"KVD3":"K=2"}},
{"name":"top4_p24","planners":24,"lanes":1,"env":{"KVD3":"K=2"},"grid_rows":[0,3]},
{"name":"top3_p12","planners":12,"lanes":1,"env":{"KVD3":"K=2"},"grid_rows":[0,2]},
{"name":"top3_p24_ppc2","planners":24,"lanes":1,"env":{"KVD3":"K=2,PPC=2"},"grid_rows":[0,2]},
{"name":"top3_p24_ppc2_ps8","planners":24,"lanes":1,"env":{"KVD3":"K=2,PPC=2,PSTAGE=8"},"grid_rows":[0,2]},
{"name":"top3_p16_ppc2","planners":16,"lanes":1,"env":{"KVD3":"K=2,PPC=2"},"grid_rows":[0,2]},
{"name":"top4_p48_ppc2","planners":48,"lanes":1,"env":{"KVD3":"K=2,PPC=2"},"grid_rows":[0,3]}]'
env W=/home/pjosipovic/tt-metal-worktrees/kvd-strip KVD_DESIGN=3 KVD_ABLATE="$CFG" TT_METAL_SHM_TRACKING_DISABLED=1 LOGURU_LEVEL=WARNING \
  $S/kvd_run_mesh.sh 8x4 iso2.log tests/nightly/blackhole/sdpa/test_sparse_kv_dispatch.py::test_dispatch_ablate -s --tb=short
grep -E "KVDA .* L[0-9]+: |TT_FATAL|Error" $S/iso2.log | sed 's/.*KVDA/KVDA/' | cut -c1-200
grep -m1 EXIT= $S/iso2.log
echo ISO2_DONE
