#!/usr/bin/env python3
"""console1762g.py OUT_ROOT: one more request for the library prompt, seed 42 (the first came back 'completed' with
no file): token st2s-t-s42r2 of console1762f.py's set, same call through task 1745's script. The key is read inside
that script and never printed, logged, copied or moved. No device job."""
import importlib.util, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("console1745", os.path.join(HERE, "..", "t1745", "console1745.py"))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
_c = json.load(open(os.path.join(HERE, "cases1762t.json")))
mod.CASES = {"st2": _c["st2"], "st3": _c["st3"]}
mod.TOKEN = re.compile(r"(st2|st3)s-(t)-s(42|43)(r2)?$")
ok = bool(mod.one(sys.argv[1], "st2s-t-s42r2"))
print("CONSOLE1762G DONE ok=%s" % ok, flush=True)
sys.exit(0 if ok else 1)
