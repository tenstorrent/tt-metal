#!/usr/bin/env python3
"""console1762f.py OUT_ROOT: the library and doorstep prompts (cases st2, st3 of cases1762t.json), seeds 42 and 43,
text alone, on TT Console's
LightX2V, through task 1745's script (tt-project/t1745/console1745.py) loaded as a module: same call, same record.
The key is read inside that script and goes only to console.tenstorrent.com; it is never printed, logged, copied or
moved. One clip each: OUT_ROOT/clips/ttc-lx-st<2 or 3>s-t-s<seed>/. No device job."""
import importlib.util, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("console1745", os.path.join(HERE, "..", "t1745", "console1745.py"))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
_c = json.load(open(os.path.join(HERE, "cases1762t.json")))
mod.CASES = {"st2": _c["st2"], "st3": _c["st3"]}
mod.TOKEN = re.compile(r"(st2|st3)s-(t)-s(42|43)(r2)?$")
out = sys.argv[1]
ok = True
for tok in ("st2s-t-s42", "st2s-t-s43", "st3s-t-s42", "st3s-t-s43"):
    ok = bool(mod.one(out, tok)) and ok
print("CONSOLE1762F DONE ok=%s" % ok, flush=True)
sys.exit(0 if ok else 1)
