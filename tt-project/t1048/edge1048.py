#!/usr/bin/env python3
"""edge1048.py: the chat agent's bandnoise.py in the shelf-edge window of each hedgehog seed-42 clip of the low-res row.

The window is the 96x96 crop of the edge sheets (windows.json, "edge"), placed on the stills before any measure.
Writes lowres-upscale/edge-measures.jsonl (one row a clip; a rerun skips what is there) and prints the table.
Run: harness/bin/fasth3-cpu $PY -I t1048/edge1048.py
"""
import contextlib, io, json, os, re, runpy, sys, time

D = "/home/smarton/fasth3/private/fine-noise/lowres-upscale/"
TOOLS = "/home/smarton/chat-run/"
OUT = D + "edge-measures.jsonl"


def run_tool(name, *args):
    argv, out = sys.argv, io.StringIO()
    sys.argv = [TOOLS + name, *map(str, args)]
    try:
        with contextlib.redirect_stdout(out):
            runpy.run_path(TOOLS + name, run_name="__main__")
    finally:
        sys.argv = argv
    return [json.loads(x) for x in out.getvalue().splitlines() if x.startswith("{")]


def bands(rec):
    return {b: [float(v) for v in re.split("[/=]", rec[b])[:2]] for b in ("b1", "b2", "b3", "b4")}


win = json.load(open(D + "windows.json"))
have = {}
if os.path.exists(OUT):
    for line in open(OUT):
        r = json.loads(line)
        have[r["key"]] = r
for key in sorted(win):
    if "edge" not in win[key] or key in have:
        continue
    path = TOOLS + "ref/" + key[4:] if key.startswith("ref:") else D + "clips/" + key + ".mp4"
    x, y = win[key]["edge"]
    t0 = time.time()
    r = {"key": key, "kind": "edge", "win": [x, y, 96, 96], "band": bands(run_tool("bandnoise.py", f"{path}@{x}:{y}:96:96")[0]),
         "file": path, "at": time.strftime("%H:%M PST %m-%d"), "took_s": round(time.time() - t0, 1)}
    have[key] = r
    with open(OUT, "a") as f:
        f.write(json.dumps(r) + "\n")
print("shelf-edge window (96x96, hedgehog seed 42), bandnoise flicker / amount, gray levels: b1 1-3 px, b2 3-7 px, b3 7-15 px")
for key in sorted(have, key=lambda k: (not k.startswith("ref:"), k)):
    b = have[key]["band"]
    print("%-40s %s" % (key, "   ".join("%s %.2f / %.2f" % (n, b[n][0], b[n][1]) for n in ("b1", "b2", "b3"))))
