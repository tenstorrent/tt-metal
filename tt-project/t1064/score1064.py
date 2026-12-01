#!/usr/bin/env python3
"""score1064.py: the chat agent's measures on one clip after another (task 1064, CPU only).

  harness/bin/fasth3-score --py t1064/score1064.py OUT.jsonl TAG=CLIP@x:y ...   (a TAG already in OUT is skipped)

Per clip, with the tools of /home/smarton/chat-run run as they are (read only, in this process, python -I):
  bandnoise.py on the 128x128 fur window at x:y and on the whole frame: F / A of the 1-3 px band (b1) and of 3-7 px (b2)
  finenoise.py: tex_ratio        shimmer.py: shimmer (median) and shimmer_p90 (the worst tenth)
"""
import contextlib
import io
import json
import os
import re
import runpy
import sys
import time

if not sys.flags.isolated:  # other people's clips are read below: never with the caller's PYTHON* settings on the path
    os.execv(sys.executable, [sys.executable, "-I", *sys.argv])
sys.dont_write_bytecode = True
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ["PATH"] = f"{HERE / 'shim'}:{os.environ['PATH']}"  # the tools' ffmpeg decodes with one thread
TOOLS = Path("/home/smarton/chat-run")


def run_tool(name, *args):
    """The chat agent's script, run as it is with its own command line, in this process; the JSON lines it prints."""
    argv, out = sys.argv, io.StringIO()
    sys.argv = [str(TOOLS / name), *map(str, args)]
    try:
        with contextlib.redirect_stdout(out):
            runpy.run_path(str(TOOLS / name), run_name="__main__")
    finally:
        sys.argv = argv
    return [json.loads(x) for x in out.getvalue().splitlines() if x.startswith("{")]


def fa(rec, band):
    return [float(v) for v in re.split("[/=]", rec[band])[:2]]


def main(out_path, specs):
    done = set()
    if os.path.exists(out_path):
        done = {json.loads(x)["tag"] for x in open(out_path) if x.strip()}
    for spec in specs:
        tag, _, rest = spec.partition("=")
        if tag in done:
            continue
        path, _, win = rest.partition("@")
        t0 = time.time()
        fur = run_tool("bandnoise.py", f"{path}@{win}:128:128")[0]
        whole = run_tool("bandnoise.py", path)[0]
        fine = run_tool("finenoise.py", path)[0]
        shim = run_tool("shimmer.py", path)[0]
        row = {"tag": tag, "clip": path, "win": win, "fur_b1": fa(fur, "b1"), "fur_b2": fa(fur, "b2"), "whole_b1": fa(whole, "b1"),
               "whole_b2": fa(whole, "b2"), "tex_ratio": fine.get("tex_ratio"), "tex_sigma": fine.get("tex_sigma"), "tex_fine": fine.get("tex_fine"),
               "shimmer": shim.get("shimmer"), "shimmer_p90": shim.get("shimmer_p90"), "noise_rms": shim.get("noise_rms"),
               "detail": shim.get("detail"), "took_s": round(time.time() - t0, 1)}
        with open(out_path, "a") as fh:
            fh.write(json.dumps(row) + "\n")
        print("scored", json.dumps(row), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
