#!/usr/bin/env bash
# sweep.sh <round> <grid lead|scope> <cells...>: base / mix0 / rt / rt0 per cell, order rotated per cell.
cd "$(dirname "$0")"; r=$1; g=$2; shift 2
if [ $g = lead ]; then G="BENCH_LEAD=1"; else G="BENCH_SIDE=both BENCH_FORM=ab BENCH_PROGRAM_SUPPORT=20000"; fi
declare -A V=([base]="" [mix0]="BENCH_NOC_MIX_PERIOD=0" [rt]="RTNOC=1" [rt0]="RTNOC=1 BENCH_NOC_MIX_PERIOD=0")
order=(base mix0 rt rt0); i=0
for c in "$@"; do
  for k in 0 1 2 3; do v=${order[$(( (k + i + r) % 4 ))]}; ./run.sh ${r}_${g}_${c}_$v $c $G ${V[$v]} | grep -v "new/stock"; done
  i=$((i + 1))
done
