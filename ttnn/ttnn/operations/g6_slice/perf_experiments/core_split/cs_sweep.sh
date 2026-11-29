#!/usr/bin/env bash
# cs_sweep.sh <tag> <new|stock> <ids> [VAR=VALUE ...]: one sweep.sh process of the core_split exp copy with the
# given G6CS_* knobs; writes results/<tag>.json = {id: [median_ns, cores, ok]}.
set -u
R=/localdev/pmilojevic/campaign/bh-qb-15/slots/chip0
H=$R/ttnn/ttnn/operations/g6_slice/perf_experiments/core_split
tag=$1; side=$2; ids=$3; shift 3
for kv in "$@"; do export "$kv"; done
export BENCH_OP_MODULE=ttnn.operations.g6_slice.perf_experiments.core_split.exp.g6_slice
$R/generated/meta/g6_slice/bench/p1/sweep.sh core_split_$tag $side $ids | tail -1
python3 $H/cs_parse.py $R/generated/meta/g6_slice/bench/p1/sweep_core_split_${tag}_${side} $H/results/${tag}_${side}.json
