#!/bin/bash
S=/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad
PY=/home/pjosipovic/tt-metal/python_env/bin/python3
T="models/demos/deepseek_v3_d_p/tests/sparse_mla/test_sparse_mla_perf.py::test_sparse_mla_perf -k no_indexer -s --tb=line"
for pair in "m8x4 8x4" "mcarve carve"; do
  set -- $pair; tag=$1; mesh=$2
  rm -rf $S/spike_out/$tag; rm -f $S/spike_${tag}_summary.log
  $S/spike_ab.sh $mesh $tag 1 $T > /dev/null 2>&1
  echo "== $tag"; for a in A B; do echo "$a: $(grep -h ' untraced: \| traced: ' $S/spike_${tag}_${a}1.log | sed 's/ (max.*//; s/glm_5_3-no_indexer sparse MLA //; s/Galaxy 4x4 subtorus //; s/Galaxy //' | grep -v Gate | tr '\n' ' ' | cut -c1-200)"; done
  $PY $S/cmp_out.py $S/spike_out/$tag/A $S/spike_out/$tag/B
done
