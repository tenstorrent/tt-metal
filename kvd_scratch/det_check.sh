#!/bin/bash
S=/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad
PY=/home/pjosipovic/tt-metal/python_env/bin/python3
for t in d1 d2; do
  rm -rf $S/spike_out/$t; rm -f $S/spike_${t}_summary.log
  $S/spike_ab.sh 8x4 $t 1 models/demos/deepseek_v3_d_p/tests/sparse_mla/test_sparse_mla_perf.py::test_sparse_mla_perf -k no_indexer -s --tb=line > /dev/null 2>&1
  cut -c1-150 $S/spike_${t}_summary.log
done
echo "A d1 vs B d1:"; $PY $S/cmp_out.py $S/spike_out/d1/A $S/spike_out/d1/B
echo "A d1 vs B d2:"; $PY $S/cmp_out.py $S/spike_out/d1/A $S/spike_out/d2/B
echo "B d1 vs B d2:"; $PY $S/cmp_out.py $S/spike_out/d1/B $S/spike_out/d2/B
echo "A d1 vs A d2:"; $PY $S/cmp_out.py $S/spike_out/d1/A $S/spike_out/d2/A
