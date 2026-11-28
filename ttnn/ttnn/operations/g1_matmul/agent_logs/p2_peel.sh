#!/bin/bash
# Perf 2 breakdown: cumulative peel (one fresh run per variant) on the given perf-bench cases.
# usage: p2_peel.sh <case>...   -> agent_logs/p2_peel.txt
cd "$(git rev-parse --show-toplevel)"
S=ttnn/ttnn/operations/g1_matmul/agent_logs/r3_prof.sh
declare -A V=(
 [a_full]=""
 [b_noreads]="ABLATE_DEFINES='GM_ABLATE_DM'"
 [c_writeonly]="ABLATE_DEFINES='GM_ABLATE_DM+GM_ABLATE_MM'"
 [d_nowrites]="OUT_SPLIT_ALL_BLOCKS=False;TAIL_NC_PCT=0;ABLATE_DEFINES='GM_ABLATE_WR'"
 [e_readsonly]="OUT_SPLIT_ALL_BLOCKS=False;TAIL_NC_PCT=0;ABLATE_DEFINES='GM_ABLATE_WR+GM_ABLATE_MM'"
 [f_mathonly]="OUT_SPLIT_ALL_BLOCKS=False;TAIL_NC_PCT=0;ABLATE_DEFINES='GM_ABLATE_WR+GM_ABLATE_DM'"
 [g_all]="OUT_SPLIT_ALL_BLOCKS=False;TAIL_NC_PCT=0;ABLATE_DEFINES='GM_ABLATE_WR+GM_ABLATE_DM+GM_ABLATE_MM'"
 [h_nomath]="ABLATE_DEFINES='GM_ABLATE_MM'"
)
for k in $(echo "${!V[@]}" | tr ' ' '\n' | sort); do
  G1_MATMUL_NOCHECK=1 G1_MATMUL_KNOBS="${V[$k]}" bash $S "$k" "$@" | awk '{split($3,a,"=");if(a[2]>6000)print}'
done
