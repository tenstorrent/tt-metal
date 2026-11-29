#!/bin/bash
S=/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad
T=models/demos/deepseek_v3_d_p/tests/sparse_mla/test_sparse_mla_perf.py
for t in parts compact exact; do
  KVD_DESIGN=3 $S/kvd_run_mesh.sh 8x4 rb_$t.log tests/nightly/blackhole/sdpa/test_sparse_kv_dispatch.py::test_dispatch_$t -v --tb=short
  echo "$t: $(grep -c '^PASSED tests' $S/rb_$t.log) passed, $(grep -c '^FAILED tests' $S/rb_$t.log) failed, $(grep -c '^SKIPPED' $S/rb_$t.log) skipped $(tail -1 $S/rb_$t.log)"
  grep "^FAILED tests" $S/rb_$t.log | cut -c1-220 | head -5; grep -m3 "Downgrading" $S/rb_$t.log | cut -c1-200
done
while ! grep -q "^EXIT=" $S/build_mainbase.log; do sleep 30; done
grep "^EXIT=" $S/build_mainbase.log
for mesh in 8x4 carve; do
  tag=rb_$mesh; rm -rf $S/abm_out/$tag; rm -f $S/abm_${tag}_*
  $S/abm.sh $mesh $tag 3 $T::test_sparse_mla_perf $T::test_sparse_mla_real_data_perf -k glm_5_3 -s --tb=line
  ARMS=P $S/abm.sh $mesh $tag 1 $T::test_sparse_mla_perf $T::test_sparse_mla_real_data_perf -k glm_5_3 -s --tb=line
  echo "== $mesh exactness (branch push P vs dispatch C):"; /home/pjosipovic/tt-metal/python_env/bin/python3 $S/cmp_out.py $S/abm_out/$tag/P $S/abm_out/$tag/C
  /home/pjosipovic/tt-metal/python_env/bin/python3 $S/abm_ratio.py $tag 3 > $S/abm_${tag}_table.txt; cat $S/abm_${tag}_table.txt
done
echo CHAIN_DONE
