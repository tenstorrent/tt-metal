#!/usr/bin/env python3
"""console1762.py OUT_ROOT [SEED...]: the cafe prompt (case st1 of cases1762t.json), text alone, on TT Console's
LightX2V, through task 1745's script (tt-project/t1745/console1745.py) loaded as a module: same call, same record.
The key is read inside that script and goes only to console.tenstorrent.com; it is never printed, logged, copied or
moved. One clip per seed: OUT_ROOT/clips/ttc-lx-st1s-t-s<seed>/. No device job."""
import importlib.util, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("console1745", os.path.join(HERE, "..", "t1745", "console1745.py"))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
mod.CASES = {"st1": json.load(open(os.path.join(HERE, "cases1762t.json")))["st1"]}
mod.TOKEN = re.compile(r"(st1)s-(t)-s(42|43)(r2)?$")
out = sys.argv[1]
ok = True
for seed in sys.argv[2:] or ["42", "43"]:
    ok = bool(mod.one(out, "st1s-t-s%s" % seed)) and ok
print("CONSOLE1762 DONE ok=%s" % ok, flush=True)
sys.exit(0 if ok else 1)
