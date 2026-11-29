#!/bin/bash
# short-context full layer: dispatch vs push vs no pre-send, on each grid (8x4, real L58/L42 64k; kvd-pr)
S=/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad
W=/home/pjosipovic/tt-metal-worktrees/kvd-pr
P=models/demos/deepseek_v3_d_p/tests/sparse_mla/test_sparse_mla_perf.py
ids=("$P::test_sparse_mla_real_data_perf[blackhole-galaxy-8x4-glm_5_3-no_indexer-L58-median-64k]" "$P::test_sparse_mla_real_data_perf[blackhole-galaxy-8x4-glm_5_3-no_indexer-L42-max-64k]")
for arm in a_dispatch b_push_top d_noop_top e_noop_pushgrid a2_dispatch; do
  case $arm in
    a_dispatch|a2_dispatch) e=();;
    b_push_top) e=(SPARSE_MLA_KV_DISPATCH=0 SCRATCH_TOP_GRID=1);;
    d_noop_top) e=(SCRATCH_PRESEND_NOOP=1);;
    e_noop_pushgrid) e=(SPARSE_MLA_KV_DISPATCH=0 SCRATCH_PRESEND_NOOP=1);;
  esac
  env W=$W "${e[@]}" TT_METAL_SHM_TRACKING_DISABLED=1 LOGURU_LEVEL=ERROR SCRATCH_REAL_BOTH=1 timeout 3600 $S/kvd_run_mesh.sh 8x4 dig_$arm.log "${ids[@]}" -s --tb=line > /dev/null 2>&1
  echo "$arm: $(grep -hE '^glm_5_3(-no_indexer)? sparse MLA .* traced: ' $S/dig_$arm.log | sed -E 's/ sparse MLA Galaxy real / /; s/ \(max.*//' | tr '\n' ';')"
done
echo DIG_DONE
