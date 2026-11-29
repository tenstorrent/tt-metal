#!/bin/bash
S=/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad
T=models/demos/deepseek_v3_d_p/tests/sparse_mla/test_sparse_mla_perf.py::test_sparse_mla_real_data_perf
env W=/home/pjosipovic/tt-metal-worktrees/kvd-strip SPARSE_MLA_KVD_SPIKE=1 SPARSE_MLA_KVD_REPLAY=1 SPARSE_MLA_KVD_SPIKE_TOP=3 \
  SPARSE_MLA_KVD_SPIKE_PRESEND_PLANNERS=24 KVD_PLACEMENT_LOG=1 TT_LOGGER_LEVEL=Info KVD_DESIGN=3 KVD3=K=2,PPC=2 \
  TT_METAL_SHM_TRACKING_DISABLED=1 LOGURU_LEVEL=ERROR \
  $S/kvd_run_mesh.sh 8x4 top3m.log $T -k "L42-max-512k" -s --tb=line
echo "== top3 ppc2 p24 8x4 L42 512K: $(grep -hE '^glm_5_3\S* sparse MLA .* traced: ' $S/top3m.log | sed -E 's/.*(glm_5_3\S*) sparse MLA .* traced: ([0-9.]+) ms.*/\1 \2;/' | sed 's/glm_5_3-no_indexer/shared/; s/glm_5_3 /full /' | tr '\n' ' ') $(grep -m1 EXIT= $S/top3m.log) $(grep -m1 -oE 'TT_FATAL[^\\]{0,200}' $S/top3m.log)"
grep "KVDPL" $S/top3m.log | grep "\[0, 0\]" | sort -u | sed 's/.*KVDPL //; s/ (sparse.*//' | head -0
echo TOP3M_DONE
