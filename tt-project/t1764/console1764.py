#!/usr/bin/env python3
"""console1764.py OUT_ROOT TOKEN...: task 1764's one request kind on TT Console's LightX2V, by task 1745's script
(tt-project/t1745/console1745.py, used unchanged: same call, same key handling, same record). Only the scene differs:
  ows-a-s42, ows-a-s43   start picture, the owl scene of tt-project/t1764/cases1764.json (token ow), 10 s.
The key is read inside console1745.py's process from the projects' secret file and goes only to
console.tenstorrent.com; this wrapper never reads, prints, logs, copies or moves it. No device job."""
import importlib.util, json, re, sys

spec = importlib.util.spec_from_file_location("console1745", "/home/smarton/fasth3/tt-metal/tt-project/t1745/console1745.py")
c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)
c.CASES = json.load(open("/home/smarton/fasth3/tt-metal/tt-project/t1764/cases1764.json"))
c.PIC = "/home/smarton/fasth3/data/t1065/frames/c1-s42-first.png"
c.TOKEN = re.compile(r"(ow)s-(a)-s(42|43)()$")

if __name__ == "__main__":
    ok = [c.one(sys.argv[1], t) for t in sys.argv[2:]]
    print("done", sum(ok), "of", len(ok), flush=True)
