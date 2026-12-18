# SPDX-License-Identifier: Apache-2.0
"""In-process expert schedule comparisons with identical residuals, exchanges and weights."""

import json
import time
from contextlib import ExitStack
from unittest.mock import patch

import torch


def schedules():
    reuse = dict(slot_reuse=256, shared_ahead=1)
    publish = dict(w2_quarters=True, publish_rows=4)
    return {
        "prefetch": dict(shared_ahead=1),
        "reuse": reuse,
        "publish": dict(**reuse, **publish),
        "planner": dict(**reuse, **publish, planner=4),
        "lag": dict(lane_plan=3, planner=4, shared_ahead=1, **publish),
    }


def compare(rt, trace, build, read, repeats, index):
    def run(name, target):
        rt.replay(target)
        rt.sync()
        start = time.perf_counter()
        for _ in range(repeats):
            rt.replay(target)
        rt.sync()
        elapsed = (time.perf_counter() - start) / repeats
        values = read()
        if len(values) != 4:
            raise ValueError(f"Expected 4 ranks in {name} on layer {index}")
        for r, (a, b) in enumerate(zip(expected, values, strict=True)):
            if a.shape != b.shape or a.dtype != b.dtype or not torch.equal(a.view(torch.uint8), b.view(torch.uint8)):
                raise ValueError(f"Output mismatch in {name} on layer {index}, rank {r}")
        return elapsed

    expected = read()
    results = dict(first=run("first", trace))
    choices = list(schedules().items())
    if index % 4 >= 2:
        choices.reverse()
    for name, settings in choices:
        op = build(settings)
        op()
        rt.sync()
        trial = rt.capture(op)
        try:
            results[name] = run(name, trial)
        finally:
            rt.release(trial)
    results["last"] = run("last", trace)
    print("expert comparison", index, json.dumps(results), flush=True)
    return results


def check(p, model, index, trace, repeats):
    import ttnn

    from .moe.prompt.front import Prompt

    layer = model.layers[index]
    if not layer.dual or p.sizes[-1] != 4096:
        raise ValueError("Comparisons require split weights and T4096")
    x = p.residuals
    dst = x[(index + 1) % 3]

    def build(settings):
        with ExitStack() as stack:
            for key, value in settings.items():
                stack.enter_context(patch.object(Prompt, key, value))
            op, _ = Prompt(layer, p.exchange, x[(index - 1) % 3], x[index % 3], dst, 4096).bind()
            return op

    def read():
        return [ttnn.to_torch(t).contiguous().clone() for t in ttnn.get_device_tensors(dst)]

    return compare(p.rt, trace, build, read, repeats, index)
