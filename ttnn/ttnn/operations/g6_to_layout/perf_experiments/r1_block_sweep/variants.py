"""Builds G6_VARIANTS JSON for test_probe_p2_ab.py. Usage: python3 variants.py name[:K=V,K=V] ...
'base' = the op's own program descriptor; 'op_<x>:K=V' = the op's pd with overrides; any other name = this dir's variant pd with knob overrides.
Values: ints, True/False, None."""
import json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PD = str(HERE / "explore" / "explore_program_descriptor.py")  # exploration knobs
REC = str(HERE / "r1_block_sweep_program_descriptor.py")  # the recommended schedule
out = []
for arg in sys.argv[1:]:
    name, _, kv = arg.partition(":")
    if name == "base":
        out.append({"name": "base"})
        continue
    if name.startswith("rec"):  # rec[_<x>]: the recommended program descriptor (with optional overrides)
        knobs = {}
        for item in filter(None, kv.split(",")):
            k, v = item.split("=")
            knobs[k] = int(v) if v.lstrip("-").isdigit() else v
        out.append({"name": name, "pd": REC, "knobs": knobs})
        continue
    op_pd = name.startswith("op_")  # op_<name>: the op's own program descriptor with knob overrides
    knobs = {}
    for item in filter(None, kv.split(",")):
        k, v = item.split("=")
        knobs[k] = {"True": True, "False": False, "None": None}.get(
            v, None if v == "None" else (int(v) if v.lstrip("-").isdigit() else v)
        )
    out.append({"name": name, "knobs": knobs} if op_pd else {"name": name, "pd": PD, "knobs": knobs})
print(json.dumps(out))
