#!/usr/bin/env python3
"""t1086 finish step, model-free: prints the done hand-off (JSON) with the VBench lines filled in.

Run by finish1086.sh, the waiting hand-off's on_pass_cmd, once post1086.done exists. It reads handoff-template.json
beside it, rewrites TABLE.txt (score1086.py table; safe to repeat) and replaces {VBENCH} with the table's VBench
comparison lines. Exit 0: the hand-off is on stdout. Exit 3: the post job did not end 0, VBench is not complete or the
table lacks its section: nothing is printed and the task wakes for a look. Safe to run twice."""
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = HERE.parents[1] / "python_env/bin/python"
TABLE = Path("/home/smarton/fasth3/private/streaming/shimmer-dense/TABLE.txt")


def stop(why):
    print(f"finish1086: {why}", file=sys.stderr)
    sys.exit(3)


def fill(x, vb):
    if isinstance(x, str):
        return x.replace("{VBENCH}", vb)
    if isinstance(x, list):
        return [fill(v, vb) for v in x]
    if isinstance(x, dict):
        return {k: fill(v, vb) for k, v in x.items()}
    return x


def main():
    done = HERE / "post1086.done"
    rc = done.read_text().strip() if done.exists() else "missing"
    if rc != "0":
        stop(f"post1086.done is {rc!r}, not 0 (21 timeout, 31 clips, 32 measures, 33 VBench): see post1086.log")
    score = [str(PY), "-I", str(HERE / "score1086.py")]
    r = subprocess.run(score + ["table"], capture_output=True, text=True)
    if r.returncode:
        stop(f"score1086.py table exited {r.returncode}: {r.stderr[-300:]}")
    r = subprocess.run(score + ["vbverdict"], capture_output=True, text=True)
    try:
        v = json.loads(r.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        stop(f"score1086.py vbverdict gave no JSON (exit {r.returncode}): {r.stderr[-300:]}")
    if not v.get("complete") or len(v.get("lines") or []) != 4:
        stop(f"VBench is not complete: {v}")
    if "7. VBench" not in TABLE.read_text():
        stop("TABLE.txt has no VBench section")
    low = [x for x in v["lines"] if x.startswith("dddd-") and "is lower by more than 1%" in x]
    if low:
        stop(f"VBench puts the proposed dense arm under ddds, so the proposal needs a look before it is sent: {low}")
    out = fill(json.loads((HERE / "handoff-template.json").read_text()), "; ".join(v["lines"]))
    if "{VBENCH}" in json.dumps(out) or out.get("status") != "done" or not out.get("message"):
        stop("the template did not fill to a done hand-off with a message")
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
