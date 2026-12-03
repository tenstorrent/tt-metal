#!/usr/bin/env bash
# usage: sweep.sh full|scope <variant: base|acc_raw|...> <case>...   one run per case (31 launches), stock + new same process
E=/localdev/pmilojevic/campaign/bh-qb-15/slots/chip0/ttnn/ttnn/operations/g6_slice/perf_experiments/lean_one_page_trim
g=$1; v=$2; shift 2
if [ $g = full ]; then F="BENCH_LEAD=1"; else F="BENCH_SIDE=both BENCH_FORM=ab BENCH_GRID=scope BENCH_PROGRAM_SUPPORT=20000"; fi
T=""; [ $v != base ] && T="LEAN_TRIM=$v"
for c in "$@"; do $E/run.sh ${g}_${c}_${v} $c $F BENCH_LAUNCHES=31 $T | grep "rc=\|speedup" | paste -sd' '; done
