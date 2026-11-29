#!/bin/bash
S=/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad
PY=/home/pjosipovic/tt-metal/python_env/bin/python3
tag=carve_gate; rm -rf $S/spike_out/$tag; rm -f $S/spike_${tag}_summary.log
ARMS="A C" $S/ab3.sh carve $tag 3 models/demos/deepseek_v3_d_p/tests/sparse_mla/test_sparse_mla_perf.py::test_sparse_mla_perf -k glm -s --tb=line
for a in A C; do for i in 1 2 3; do grep -E " (un)?traced: " $S/spike_${tag}_$a$i.log | sed "s/^/$a$i /" | cut -c1-90; done; done
echo "A vs C:"; $PY $S/cmp_out.py $S/spike_out/$tag/A $S/spike_out/$tag/C
