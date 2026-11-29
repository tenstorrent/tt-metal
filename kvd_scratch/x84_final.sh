#!/bin/bash
S=/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad
PY=/home/pjosipovic/tt-metal/python_env/bin/python3
tag=x84_g40; rm -rf $S/spike_out/$tag; rm -f $S/spike_${tag}_summary.log
ARMS="A C" $S/ab3.sh 8x4 $tag 3 models/demos/deepseek_v3_d_p/tests/sparse_mla/test_sparse_mla_perf.py::test_sparse_mla_real_data_perf -k no_indexer -s --tb=line
ARMS="A C" $S/ab3.sh 8x4 ${tag}_gate 3 models/demos/deepseek_v3_d_p/tests/sparse_mla/test_sparse_mla_perf.py::test_sparse_mla_perf -k glm -s --tb=line
cat $S/spike_${tag}_summary.log $S/spike_${tag}_gate_summary.log
$PY $S/ratio3.py $tag 3; $PY $S/ratio3.py ${tag}_gate 3
echo "A vs C:"; $PY $S/cmp_out.py $S/spike_out/$tag/A $S/spike_out/$tag/C; $PY $S/cmp_out.py $S/spike_out/${tag}_gate/A $S/spike_out/${tag}_gate/C
