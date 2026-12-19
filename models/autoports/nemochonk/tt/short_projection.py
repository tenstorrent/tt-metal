# SPDX-License-Identifier: Apache-2.0
"""Paired T128 GDP and expert comparison with the other programs unchanged."""

import statistics
import time
from unittest.mock import patch

import torch

import ttnn

from .gdp.mixer import ProjectionPair
from .moe.prompt.front import Prompt
from .page_order import cold_table


def compare(adapter, tokens, depth, trials, snapshot, *, fourth=False, pipeline="control"):
    g = adapter.generator
    model = g.model
    p = model.prompt
    rt = p.rt
    assert len(tokens) == 128 and ProjectionPair.short_pipeline == "control"
    if pipeline == "control":
        assert not ProjectionPair.short_w1_depth
    else:
        assert ProjectionPair.short_w1_depth == depth == 8 and not fourth and pipeline in ProjectionPair.short_pipelines
        print("Comparing T128 release depth 8 against", pipeline, flush=True)
    control = p.bindings[128].programs
    assert not (fourth and Prompt.short_fourth)
    tested = "ME" if fourth else "M"
    count = 60 if fourth else 32
    with (
        patch.object(ProjectionPair, "short_w1_depth", depth),
        patch.object(ProjectionPair, "short_pipeline", pipeline),
        patch.object(Prompt, "short_fourth", 3 if fourth else Prompt.short_fourth),
    ):
        test = p.bind(model, adapter.cache, 128).programs
    kinds = "I" + model.pattern
    candidate = tuple(b if kind in tested else a for kind, a, b in zip(kinds, control, test, strict=True))
    assert sum(a is not b for a, b in zip(candidate, control, strict=True)) == count
    rt.put(p.table, g._table(cold_table(g.pages), 1, 1))
    p.inputs(tokens, 0, 0)
    rt.sync()

    residuals = {}
    states = {}

    def eager(ops):
        for idx, (op, kind) in enumerate(zip(ops, kinds, strict=True)):
            op()
            if kind in tested:
                rt.sync()
                shards = ttnn.get_device_tensors(p.residuals[idx % 3])
                assert len(shards) == 4
                for rank, tensor in enumerate(shards):
                    y = ttnn.to_torch(tensor)[:384].clone()
                    assert y.shape == (384, 3072) and torch.isfinite(y).all()
                    if idx not in residuals:
                        assert ops is control
                        residuals[idx] = y
                    assert torch.equal(y, residuals[idx]), (idx, rank)
                    if pipeline != "control":
                        assert torch.equal(
                            y.contiguous().view(torch.uint8), residuals[idx].contiguous().view(torch.uint8)
                        ), (idx, rank, "residual bytes")
        p.head()
        rt.sync()
        h, _ = rt.read(p.logits, tokens=False, asynchronous=False)
        return rt.to_host(h, tokens=False, count=1).float().flatten().clone()

    def check():
        live = snapshot(adapter)
        if not states:
            states.update(live)
        assert live.keys() == states.keys()
        for key, value in live.items():
            assert torch.equal(states[key], value), key

    ref = eager(control)
    assert torch.isfinite(ref).all()
    check()
    candidate_logits = eager(candidate)
    assert torch.equal(candidate_logits, ref)
    if pipeline != "control":
        assert torch.equal(candidate_logits.view(torch.uint8), ref.view(torch.uint8))
    check()
    assert len(residuals) == count
    print(
        "paired T128 GDP and expert outputs identical" if fourth else "paired T128 GDP outputs identical",
        len(residuals),
        "all ranks; recurrent bytes",
        sum(v.numel() for v in states.values()),
        flush=True,
    )

    # Other programs, addresses and metadata are identical. Time both
    # whole-stack traces on the same command queue with alternating order.
    def launch(ops):
        for op in ops:
            op()
        p.head()

    traces = []
    samples = {0: [], 1: []}
    try:
        for ops in (control, candidate):
            traces.append(rt.capture(lambda: launch(ops)))
        rt.sync()
        for j in range(trials + 1):
            for i in (j % 2, 1 - j % 2):
                t = time.perf_counter()
                rt.replay(traces[i])
                rt.sync()
                if j:
                    samples[i].append((time.perf_counter() - t) * 1000)
                if j in (0, trials):
                    h, _ = rt.read(p.logits, tokens=False, asynchronous=False)
                    assert torch.equal(rt.to_host(h, tokens=False, count=1).float().flatten(), ref)
                    check()
        print(
            "paired T128 GDP and expert depth" if fourth else "paired T128 GDP depth",
            depth,
            "trace ms",
            *[statistics.median(v) for v in samples.values()],
            samples,
            flush=True,
        )
    finally:
        for trace in traces:
            rt.release(trace)
