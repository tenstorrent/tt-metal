#!/usr/bin/env python3
"""Task 1685 CPU fit proof: task 1496's compile proof (tt-project/t1496/cc1496.py, imported, read-only) against this
task's one private root, for one value of the kernel define SDPA_MIN_BLOCKED_PACK_TILES (4098 marked, 2 unmarked,
64 pack arm, 8 fallback pack arm).

The generated files of task 1491's profiled kernel cache (read-only) are staged under
/home/smarton/fasth3/data/t1685/cc/stage_v<value>/ with the define rewritten to <value> (the compute kernels take the
define map from defines_generated.h, the data movement kernels from -D), then compiled and linked as the JIT does.
Each job's result is kept in cc/<job>/v<value>/res.json, so the five jobs of a program may be spread over several
calls; the fit row is printed once all five are there. No device is touched.

Usage (through the CPU wrapper):  fasth3-cpu python3 cc1685.py <value> [job name ...]
       (default jobs: the 243-frame program: sdpa_trisc0 sdpa_trisc1 sdpa_trisc2 reader writer)
"""
import json
import os
import re
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "t1496"))
import cc1496 as c  # noqa: E402

VALUE = int(sys.argv[1] if len(sys.argv) > 1 and sys.argv[1].isdigit() else os.environ.get("T1685_PACK_TILES", "2"))
SRC_CACHE = c.CACHE
c.S = "/home/smarton/fasth3/data/t1685/root"
c.CC = "/home/smarton/fasth3/data/t1685/cc"
STAGE = "%s/stage_v%d" % (c.CC, VALUE)
c.CACHE = STAGE
DEF = "SDPA_MIN_BLOCKED_PACK_TILES"
P243 = ["sdpa_trisc0", "sdpa_trisc1", "sdpa_trisc2", "reader", "writer"]
VAR = "v%d" % VALUE


def stage(entry):
    """Copy one cache entry's generated files with the define set to VALUE; link its ELF folders."""
    src = os.path.join(SRC_CACHE, "kernels", entry)
    dst = os.path.join(STAGE, "kernels", entry)
    if os.path.isdir(dst):
        shutil.rmtree(dst)
    os.makedirs(dst)
    for fn in os.listdir(src):
        p = os.path.join(src, fn)
        if os.path.isdir(p):
            os.symlink(p, os.path.join(dst, fn))
            continue
        with open(p) as f:
            text = f.read()
        text, n = re.subn(r"(#define %s) \S+" % DEF, r"\1 %d" % VALUE, text)
        with open(os.path.join(dst, fn), "w") as f:
            f.write(text)
        if fn == "defines_generated.h" and entry.startswith("ring_joint_sdpa/") and not n:
            sys.exit("cc1685: %s has no %s" % (p, DEF))


def one(name):
    entry, proc, tu, kdef, kdir = c.JOBS[name]
    c.JOBS[name] = (entry, proc, tu, [("%s=%d" % (DEF, VALUE)) if d.startswith(DEF + "=") else d for d in kdef], kdir)
    r = c.build(name, VAR, c.S)
    r["value"] = VALUE
    with open(os.path.join(c.CC, name, VAR, "res.json"), "w") as f:
        json.dump(r, f, indent=1)
    return r


def main():
    names = [a for a in sys.argv[1:] if a in c.JOBS] or P243
    os.makedirs(STAGE, exist_ok=True)
    if not os.path.lexists(STAGE + "/firmware"):
        os.symlink(SRC_CACHE + "/firmware", STAGE + "/firmware")
    for e in sorted(set(c.JOBS[n][0] for n in names)):
        stage(e)
    with ThreadPoolExecutor(max_workers=4) as ex:
        for r in ex.map(one, names):
            print(json.dumps({k: r[k] for k in r if k not in ("compile_log", "link_log", "zones")}), flush=True)
    rows = []
    for n in c.JOBS:
        p = os.path.join(c.CC, n, VAR, "res.json")
        if os.path.exists(p):
            with open(p) as f:
                rows.append(json.load(f))
    bad = [r["name"] for r in rows if r.get("compile_rc") != 0 or r.get("link_rc") != 0]
    if bad:
        sys.exit("cc1685: value %d: build failed for %s (see the logs under %s)" % (VALUE, bad, c.CC))
    part = [r for r in rows if r["name"] in P243]
    if len(part) == 5:
        kern = sum(r["text"] + (r.get("data") or 0) for r in part)
        prog = kern + c.FIT_OTHER
        room = c.FIT_LIMIT - prog
        marks = sorted(r["name"] for r in part if r.get("t1496_syms"))
        row = {"fit": "243", "value": VALUE, "text_data": kern, "program_bytes": prog, "limit": c.FIT_LIMIT,
               "room": room, "ok": room >= c.FIT_MARGIN, "kernels_with_marks": marks}
        print(json.dumps(row), flush=True)
        with open(os.path.join(c.CC, "fit_%s.json" % VAR), "w") as f:
            json.dump(row, f, indent=1)
        sys.exit(0 if row["ok"] else 1)


if __name__ == "__main__":
    main()
