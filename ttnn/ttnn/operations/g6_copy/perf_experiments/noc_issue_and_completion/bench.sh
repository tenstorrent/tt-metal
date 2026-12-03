#!/usr/bin/env bash
# usage: bench.sh <variant> <outdir> <case>...   runs the op's host with this variant's kernels
# (variant = a subdir of this dir, or "stock" for ttnn.copy). Reuses the coordinator's harness.
HERE=$(cd "$(dirname "$0")" && pwd)
V=$1; O=$(cd "$HERE" && mkdir -p "$2" && cd "$2" && pwd); shift 2
cd /localdev/pmilojevic/campaign/bh-qb-15/slots/chip2
if [ "$V" = stock ]; then
  BENCH=generated/meta/g6_copy/perf1/bench_kdir.py generated/meta/g6_copy/perf1/run.sh $O/stock stock "$@"
else
  G6C_KDIR=$HERE/$V BENCH=generated/meta/g6_copy/perf1/bench_kdir.py generated/meta/g6_copy/perf1/run.sh $O/$V new "$@"
fi
