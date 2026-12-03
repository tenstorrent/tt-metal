#!/usr/bin/env bash
# r5_dram_overlap A/B: run.sh <tag> <variant spec file (python: VARIANTS list)> <case> [<case> ...]
# Builds G6_VARIANTS from a python file that defines VARIANTS (list of dicts); "pd": "r5o" expands to this
# dir's r5o_program_descriptor.py. Logs to ./logs.
HERE=/localdev/pmilojevic/campaign/bh-lb-18/slots/chip2/ttnn/ttnn/operations/g6_to_layout/perf_experiments/r5_dram_overlap
tag=$1; spec=$2; shift 2
export G6_VARIANTS=$(python3 - "$spec" "$HERE" <<'PY'
import json, sys, runpy
v = runpy.run_path(sys.argv[1])["VARIANTS"]
for d in v:
    if d.get("pd") == "r5o":
        d["pd"] = sys.argv[2] + "/r5o_program_descriptor.py"
print(json.dumps(v))
PY
)
echo "G6_VARIANTS=$G6_VARIANTS"
AB_LOGDIR=$HERE/logs bash /localdev/pmilojevic/campaign/bh-lb-18/slots/chip2/ttnn/ttnn/operations/g6_to_layout/perf_experiments/p2_coordinator/ab.sh "$tag" "$@"
