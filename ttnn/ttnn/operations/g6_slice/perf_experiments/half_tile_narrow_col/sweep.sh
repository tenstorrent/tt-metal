#!/usr/bin/env bash
# usage: sweep.sh <rep> lead|scope <case> <variant>...   (variant base = op as-is); one process per (variant)
E=/localdev/pmilojevic/campaign/bh-qb-15/slots/chip0/ttnn/ttnn/operations/g6_slice/perf_experiments/half_tile_narrow_col
r=$1; g=$2; c=$3; shift 3
if [ $g = lead ]; then F="BENCH_LEAD=1"; else F="BENCH_SIDE=both BENCH_FORM=ab"; fi
for v in "$@"; do T=""; [ $v != base ] && T="HALF_MODE=$v"
  $E/run.sh ${g}_${c}_${v}_$r $c $F $T | grep "rc=\|speedup" | paste -sd' '; done
