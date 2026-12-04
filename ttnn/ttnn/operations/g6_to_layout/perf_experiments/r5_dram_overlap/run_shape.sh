#!/usr/bin/env bash
# run_shape.sh <tag> <variant spec .py> <shape@BUFFER> [...]   e.g. 1,32,128,256@DRAM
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
AB_LOGDIR=$HERE/logs bash $HERE/ab_shape.sh "$tag" "$@"
