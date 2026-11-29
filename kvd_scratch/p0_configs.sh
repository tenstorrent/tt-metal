#!/bin/bash
S=/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad
PY=/home/pjosipovic/tt-metal/python_env/bin/python3
T="models/demos/deepseek_v3_d_p/tests/sparse_mla/test_sparse_mla_perf.py::test_sparse_mla_perf -k no_indexer -s --tb=line"
run() {  # tag mesh [env...]
  tag=$1; mesh=$2; shift 2
  rm -rf $S/spike_out/$tag; rm -f $S/spike_${tag}_summary.log
  env "$@" $S/spike_ab.sh $mesh $tag 1 $T > /dev/null 2>&1
  echo "== $tag ($mesh $*)" >> $S/p0_configs.txt
  cut -c1-170 $S/spike_${tag}_summary.log >> $S/p0_configs.txt
  $PY $S/cmp_out.py $S/spike_out/$tag/A $S/spike_out/$tag/B >> $S/p0_configs.txt
}
run c5gate stage SCRATCH_SP_AXIS=0
run c6gate carve SCRATCH_SP_AXIS=0
run c2gate 8x4 SCRATCH_FABRIC=torus_y
run c3gate 8x4 SCRATCH_FABRIC=torus_x
run c4gate 8x4 SCRATCH_FABRIC=mesh_2d
echo ALLDONE >> $S/p0_configs.txt
