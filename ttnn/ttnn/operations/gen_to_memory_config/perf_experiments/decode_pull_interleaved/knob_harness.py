"""ab_harness.py with descriptor knobs set from G6_KNOBS="NAME=pyexpr;NAME=pyexpr" (perf experiments only)."""
import os, runpy, sys
from ttnn.operations.gen_to_memory_config import gen_to_memory_config_program_descriptor as d

for item in filter(None, os.environ.get("G6_KNOBS", "").split(";")):
    k, v = item.split("=", 1)
    setattr(d, k.strip(), eval(v))
    print(f"KNOB {k}={getattr(d, k.strip())!r}", flush=True)
H = "/localdev/pmilojevic/campaign/group6/ab/to_memory_config_r7"
sys.argv = [H + "/ab_harness.py"] + sys.argv[1:]
runpy.run_path(H + "/ab_harness.py", run_name="__main__")
