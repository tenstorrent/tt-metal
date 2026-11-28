#!/usr/bin/env bash
# r1_graded_edges A/B: run_ab.sh <tag> <variant set> <case> [<case> ...]
# Variant sets name lists of knob overrides of this dir's program descriptor, whose defaults are the recommended
# graded form (G); override GRADE_HEAD_TILES/GRADE_TAIL_TILES:0, UNTILIZE_LIVE:0 to turn parts off. "base" is
# always the op's own program descriptor, run first (ORDER=rev: variants reversed, base last). Logs under ./logs. Uses p2_coordinator/ab.sh.
HERE=/localdev/pmilojevic/campaign/bh-lb-18/slots/chip2/ttnn/ttnn/operations/g6_to_layout/perf_experiments/r1_graded_edges
PD=$HERE/g6_to_layout_program_descriptor.py
tag=$1; set=$2; shift 2
V=$(python3 - "$PD" "$set" <<'PY'
import json, sys
pd, name = sys.argv[1], sys.argv[2]
def k(**kw):
    return kw
SETS = {
    # name: [(variant name, knobs)]
    "s1": [("off", k()), ("h2", k(GRADE_HEAD_TILES=2)), ("t2", k(GRADE_TAIL_TILES=2)),
           ("h2t2", k(GRADE_HEAD_TILES=2, GRADE_TAIL_TILES=2)), ("halve2", k(GRADE_TAIL_TILES=2, GRADE_TAIL_MODE=1))],
}
if name not in SETS:
    # inline: name=KNOB:VAL,KNOB:VAL;name2=...
    SETS[name] = []
    for part in name.split(";"):
        vname, _, spec = part.partition("=")
        knobs = {kk: int(vv) for kk, vv in (x.split(":") for x in spec.split(",") if x)}
        SETS[name].append((vname, knobs))
import os
variants = [{"name": "base"}] + [{"name": n, "pd": pd, "knobs": kn} for n, kn in SETS[name]]
if os.environ.get("ORDER") == "rev":  # base last: alternate the slot order between runs
    variants = variants[1:][::-1] + variants[:1]
print(json.dumps(variants))
PY
)
echo "variants: $V"
AB_LOGDIR=$HERE/logs G6_VARIANTS="$V" bash $HERE/../p2_coordinator/ab.sh "$tag" "$@"
