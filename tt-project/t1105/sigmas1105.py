#!/usr/bin/env python3
"""t1105 step 1: the request path's sigma lists, from the code's own functions in the render tree, beside
/home/smarton/fasth3/private/fine-noise/two-pass-short/SIGMAS.txt (task 1101's P4 and S2 lists). CPU only.
Usage: python -I sigmas1105.py <render tree>"""
import importlib.util
import json
import re
import sys

import torch

tree = sys.argv[1]
spec = importlib.util.spec_from_file_location("sched1105", f"{tree}/models/tt_dit/pipelines/minimax_h3/scheduler.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
S, refine_sigmas, shift_sigmas = mod.MiniMaxH3Scheduler, mod.refine_sigmas, mod.shift_sigmas


def lst(t):
    return [round(float(x), 6) for x in t]


out = {}
for name, shift in (("first pass video (shift 12)", 12.0), ("first pass audio (shift 3)", 3.0)):
    s = S(shift=shift)
    s.set_timesteps(5)  # the request's num_inference_steps=5: 4 forwards
    out[name] = lst(s.sigmas)
    out[name + " forwards"] = int(s.num_inference_steps)
sig = refine_sigmas(2, 0.3)
v, a = S(shift=12.0), S(shift=3.0)
v.set_timesteps(sigmas=sig)
a.set_timesteps(sigmas=shift_sigmas(sig, 3.0 / 12.0))
out["refine video (2 at denoise 0.3)"] = lst(v.sigmas)
out["refine audio"] = lst(a.sigmas)
ref = open("/home/smarton/fasth3/private/fine-noise/two-pass-short/SIGMAS.txt").read()
print(json.dumps(out, indent=1))
nums = set(re.findall(r"\d\.\d+", ref))
for k, vals in out.items():
    if isinstance(vals, list):
        miss = [x for x in vals if x not in (0.0, 1.0) and not any(abs(float(n) - x) < 2e-6 for n in nums)]
        print(f"{k}: {'every value is in SIGMAS.txt' if not miss else 'NOT in SIGMAS.txt: ' + str(miss)}")
