#!/usr/bin/env bash
# sweep_chunks.sh <variant> <chunk numbers...>: variant = stock | whole | lean ; JSON per chunk in p1/.
set -u
R=/localdev/pmilojevic/campaign/bh-qb-15/slots/chip0
T=$R/ttnn/ttnn/operations/g6_slice/perf_experiments/lean_tiny/tools
S=$R/generated/meta/g6_slice/bench/p1/sweep.sh
v=$1; shift
export BENCH_OP_MODULE=ttnn.operations.g6_slice.perf_experiments.lean_tiny.exp.g6_slice
for c in "$@"; do
  ids=$(cat $T/chunk$c.txt)
  case $v in
    stock) $S lean_tiny_c${c} stock $ids ;;
    whole) G6L_WHOLE=1 $S lean_tiny_c${c}whole new $ids ;;
    lean)  G6L_WHOLE=1 G6L_LEAN=nc0 G6L_L1OWN=out $S lean_tiny_c${c}lean new $ids ;;
    rec)   G6L_WHOLE=1 G6L_LEAN=auto G6L_L1OWN=out G6L_STREAM=1 $S lean_tiny_c${c}rec new $ids ;;
    *) G6L_WHOLE=1 G6L_LEAN=$v G6L_L1OWN=out $S lean_tiny_c${c}$v new $ids ;;
  esac
done
