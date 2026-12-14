#!/usr/bin/env python3
"""console1839.py OUT_ROOT SEED...: the cafe prompt (case st1 of cases1839.json, the same text as task 1762's and
task 1815's), text alone, on TT Console's LightX2V, through task 1745's script (tt-project/t1745/console1745.py)
loaded as a module: same call, same record as task 1762's seeds 42 and 43. The key is read inside that script and
goes only to console.tenstorrent.com; it is never printed, logged, copied or moved. One clip per seed:
OUT_ROOT/clips/ttc-lx-st1s-t-s<seed>/. One request at a time. No device job."""
import importlib.util, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("console1745", os.path.join(HERE, "..", "t1745", "console1745.py"))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
mod.CASES = {"st1": json.load(open(os.path.join(HERE, "cases1839.json")))["st1"]}
mod.TOKEN = re.compile(r"(st1)s-(t)-s(4[2-9]|5[0-3])(r2)?$")
out = sys.argv[1]
n = 0
for seed in sys.argv[2:]:
    ok = bool(mod.one(out, "st1s-t-s%s" % seed))
    n += ok
    print("CONSOLE1839 seed %s ok=%s" % (seed, ok), flush=True)
print("CONSOLE1839 DONE ok=%d of %d" % (n, len(sys.argv) - 2), flush=True)
sys.exit(0 if n == len(sys.argv) - 2 else 1)
