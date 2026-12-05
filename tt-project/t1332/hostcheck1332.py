"""hostcheck1332.py: CPU only, no device opened. Do the two-pass request keys of task #1332 run on old Eros's file?

Runs the tree's own request-entry check (`MiniMaxH3Pipeline._refine_schedulers`, the first call of `__call__`) and its
sampler choice (`policy.sampler`) on a bare pipeline object that holds only what those read: the transformer file's PDD
heads, read from the real file by the tree's `_read_pdd_heads`, and the shifts. Prints one line per arm: `RUNS` or
`NO2P` with the tree's error. Called by hostcheck1332.sh, which sets the load switches as task #1315's served arm."""
import inspect
import os

import models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3 import policy

TWO_PASS = {"MINIMAX_H3_LOWRES_SCALE": "2/3", "MINIMAX_H3_LOWRES_UPSCALE": "learned"}
ARMS = {  # arm: (forwards of the first pass, request keys)
    "fl-served": (4, {}),
    "fl-2p-4p3": (4, {**TWO_PASS, "MINIMAX_H3_SAMPLER": "lcm", "MINIMAX_H3_LOWRES_STEPS": "4", "MINIMAX_H3_REFINE_STEPS": "3"}),
    "fl-2p-3p1": (3, {**TWO_PASS, "MINIMAX_H3_SAMPLER": "lcm", "MINIMAX_H3_LOWRES_STEPS": "3", "MINIMAX_H3_REFINE_STEPS": "1"}),
    "fl-2p-card-sampler": (4, {**TWO_PASS, "MINIMAX_H3_SAMPLER": "euler", "MINIMAX_H3_LOWRES_STEPS": "4", "MINIMAX_H3_REFINE_STEPS": "3"}),
    "web-2p-8p3": (8, {**TWO_PASS, "MINIMAX_H3_SAMPLER": "lcm", "MINIMAX_H3_LOWRES_STEPS": "8", "MINIMAX_H3_REFINE_STEPS": "3"}),
    # what is left of the recipe once the refine pass is taken out: the low-res stage alone, both samplers
    "lowres-only-lcm": (4, {**TWO_PASS, "MINIMAX_H3_SAMPLER": "lcm", "MINIMAX_H3_LOWRES_STEPS": "4"}),
    "lowres-only-euler": (4, {**TWO_PASS, "MINIMAX_H3_SAMPLER": "euler", "MINIMAX_H3_LOWRES_STEPS": "3"}),
}  # fmt: skip

p = object.__new__(pm.MiniMaxH3Pipeline)
p.transformer_file = os.environ["H3_TRANSFORMER_FILE"]
p.video_shift, p.audio_shift = pm.VIDEO_SHIFT, pm.AUDIO_SHIFT
p._host_log = lambda message: print("HOSTLOG", message)
p._pdd = p._read_pdd_heads()
contract = None if p._pdd is None else p._pdd["contract"]
print("FILE", p.transformer_file, "PDD heads:", None if contract is None else f"grid {contract['pdd_steps']}, trained steps {contract['pdd_step_indices']}")  # fmt: skip
src, first = inspect.getsourcelines(pm)
for n, line in enumerate(src, first or 1):
    if "the LCM step has no form" in line or "no refine pass for a file with PDD heads" in line:
        print(f"TREE pipeline_minimax_h3.py:{n}: {line.strip()[:160]}")
base = dict(os.environ)
for arm, (forwards, keys) in ARMS.items():
    os.environ.clear()
    os.environ.update(base)
    os.environ.update(keys)
    errors = []
    try:
        p._refine_schedulers()
    except ValueError as error:
        errors.append(f"refine pass: ValueError: {error}")
    lcm = policy.sampler(os.environ, None, ("fl2v", forwards), None) == "lcm"
    if lcm and p._pdd is not None:  # the condition of the tree's raise in the denoise (TREE line above)
        errors.append("sampler: ValueError: the LCM step has no form for a model that takes step endpoints or has PDD heads: use the Euler sampler")  # fmt: skip
    if policy.refine_steps(os.environ) == 0 and int(os.environ.get("MINIMAX_H3_LOWRES_STEPS", "0")) >= forwards:
        errors.append(f"low-res stage: with no refine pass its {forwards} forwards leave none of the request's {forwards} for full size: one pass at full size (`_lowres_stage`)")  # fmt: skip
    print("NO2P" if errors else "RUNS", arm, "keys", " ".join(f"{k}={v}" for k, v in sorted(keys.items())) or "none", "|", " || ".join(errors) or "no refusal at the request's entry")  # fmt: skip
