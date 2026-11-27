#!/bin/bash
# Refinement 7 perf tooling: the R1f-local premise on the H pass, write-only (reads + math stubbed), one fresh run each.
# Each core's output tiles are redirected to ONE DRAM bank class (tail_split.hpp GM_PROBE_OWN_BANK); mode 3 uses
# balanced nearest-bank assignments of the H pass's 64 cores (logical lin 0..63, 11 columns), solved here from
# device.get_optimal_dram_bank_to_logical_worker_assignment(noc) (NoC1: writer, NoC0: reader share).
# usage: r7_premise.sh   (prints device_ns per variant via r3_prof.sh)
cd "$(git rev-parse --show-toplevel)"
P=ttnn/ttnn/operations/g1_matmul/agent_logs/r3_prof.sh
export G1_MATMUL_NOCHECK=1
table() {  # $1 = per-bank optimal logical workers "x,y x,y ..."
  python3 - "$1" << 'PY'
import sys, numpy as np
from scipy.optimize import linear_sum_assignment
banks = [tuple(map(int, b.split(","))) for b in sys.argv[1].split()]
cores = [(l % 11, l // 11) for l in range(64)]
per = 64 // len(banks)
cost = np.array([[abs(y - banks[j // per][1]) * 2 + abs(x - banks[j // per][0]) for j in range(64)] for x, y in cores])
r, c = linear_sum_assignment(cost)
t = [0] * 64
for i, j in zip(r, c):
    t[i] = j // per
print("{" + ",".join(map(str, t)) + "}")
PY
}
T1=$(table "0,0 0,8 0,2 0,5 6,0 6,8 6,2 6,5")   # NoC1-optimal logical worker per bank (Blackhole p300c)
T0=$(table "0,9 0,0 0,7 0,3 6,9 6,1 6,6 6,4")   # NoC0
WO="GM_ABLATE_DM+GM_ABLATE_MM"
NC1="OUT_SPLIT_ALL_BLOCKS=False;TAIL_NC_PCT=0"
PR="GM_PROBE_OWN_BANK:3+TAIL_BANKS_PROBE:8+GM_PROBE_TABLE:$T1+GM_PROBE_TABLE0:$T0"
G1_MATMUL_KNOBS="$NC1;ABLATE_DEFINES='$WO'" bash $P nc1_per_tile h_pass | grep call=2048
G1_MATMUL_KNOBS="$NC1;ABLATE_DEFINES='$WO+GM_PROBE_OWN_BANK:1+TAIL_BANKS_PROBE:8'" bash $P nc1_own_any h_pass | grep call=2048
G1_MATMUL_KNOBS="$NC1;ABLATE_DEFINES='$WO+$PR'" bash $P nc1_own_near h_pass | grep call=2048
G1_MATMUL_KNOBS="ABLATE_DEFINES='$WO'" bash $P split_per_tile h_pass | grep call=2048
for pct in 20 30 40; do
  G1_MATMUL_KNOBS="OUT_SPLIT_NC_PCT=$pct;ABLATE_DEFINES='$WO+$PR'" bash $P split${pct}_own_near h_pass | grep call=2048
done
