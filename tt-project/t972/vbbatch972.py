"""t972: score the lines of a `fasth3-score --list` file one after another in ONE of blx04's 4 scoring places.

Run it only as `fasth3-score --py vbbatch972.py <list> [--max N]`. Why not `fasth3-score --list`: at 06:45 PST 11-28
other tasks' slow rows held the 4 places with 4 calls waiting, a list waits its turn again after every clip, and the
exabox route had no usable node, so the 8 fast rows a landing waits on would have taken hours.
Each clip is scored as harness/bin/fasth3-score-clip.py scores it (the same VBench call, one clip a call) and its
output and `VB {json}` line go to the line's log file. A log that another scorer holds (flock) or that already has
its VB line is left alone. --max N: stop after N clips, so a list of slow rows gives the place back in between.
"""
import fcntl
import json
import os
import sys
import tempfile
import time
import traceback
import typing

import torch

THREADS = int(os.environ.get("FASTH3_SCORE_THREADS", "2"))
torch.set_num_threads(THREADS)
torch.set_num_interop_threads(THREADS)
torch.serialization.add_safe_globals([typing.OrderedDict])

from vbench import VBench  # noqa: E402  (after the thread limits)

DIMS = ["subject_consistency", "background_consistency", "motion_smoothness", "dynamic_degree", "imaging_quality"]


def score(path, tag, dims):
    with tempfile.TemporaryDirectory() as tmp:
        VBench(device="cpu", full_info_dir="", output_path=tmp).evaluate(
            videos_path=path, name="eval", dimension_list=dims, prompt_list=[], mode="custom_input"
        )
        raw = json.load(open(os.path.join(tmp, "eval_eval_results.json")))
    return "VB " + json.dumps({"tag": tag, **{k: v[0] for k, v in raw.items()}})


most = int(sys.argv[sys.argv.index("--max") + 1]) if "--max" in sys.argv else None
made = bad = 0
for row in open(sys.argv[1]).read().splitlines():
    if not row.strip() or (most is not None and made + bad >= most):
        continue
    path, tag, dims, log = row.split()
    fd = os.open(log, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(f"vbbatch972: {tag}: another scorer holds its log", flush=True)
        os.close(fd)
        continue
    if any(line.startswith("VB ") for line in open(log, errors="replace")):
        os.close(fd)
        continue
    os.ftruncate(fd, 0)
    sys.stdout.flush(), sys.stderr.flush()
    out, err = os.dup(1), os.dup(2)
    os.dup2(fd, 1), os.dup2(fd, 2)  # the clip's output goes to its log, as on the list route
    t0, ok = time.time(), False
    try:
        print(score(path, tag, DIMS if dims == "-" else dims.split(",")), flush=True)
        ok = True
    except Exception:
        traceback.print_exc()
    finally:
        sys.stdout.flush(), sys.stderr.flush()
        os.dup2(out, 1), os.dup2(err, 2)
        os.close(out), os.close(err), os.close(fd)
    made, bad = made + ok, bad + (not ok)
    print(f"vbbatch972: {tag} {'done' if ok else 'FAILED'} in {time.time() - t0:.0f} s", flush=True)
print(f"vbbatch972: {made} clip(s) scored, {bad} failed", flush=True)
sys.exit(1 if bad else 0)
