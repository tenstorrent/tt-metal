# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Measure one fixed batch-1 stage and count the routing work on every owner."""

import json
from statistics import median
from time import perf_counter

import torch

import ttnn
from models.demos.deepseek_v3_d_p.tests.measure.trace import TracedStep
from models.demos.nemochonk_flash_422b_a24b_preview.tests.moe_reference import check_routed_traffic, packed_route_rows
from models.demos.nemochonk_flash_422b_a24b_preview.tt.stage import CHUNK


def routing_ids(layer, width=1):
    """Read each owner once per forward and recover the logical lane and token order."""
    block = layer.feed_forward._block(CHUNK * width, width)
    shards = [ttnn.to_torch(t).reshape(-1, 20) for t in ttnn.get_device_tensors(block.last_head.routing_rows)]
    if width == 4:
        return packed_route_rows(torch.stack(shards), block.row_blocks)[:, :, :10]
    rows = torch.cat(shards)
    assert width == 1 and tuple(rows.shape) == (CHUNK, 20), rows.shape
    return (rows[:, :10].long() & 65535).unsqueeze(0)


def routing_cost(layer, *, start=None, prefix="Flash", ids=None, width=1):
    if ids is None:
        ids = routing_ids(layer)[0]
    assert ids.shape == (CHUNK, 10) and ids.max() < 512
    count = torch.bincount(ids.flatten(), minlength=512).view(16, 32)
    tokens = count.sum(1)
    entries = (count > 0).sum(1)
    if start is not None:
        ffn = layer.feed_forward
        if not ffn.options.routed_bf8:
            check_routed_traffic(ffn._routed_layout(ffn._block(CHUNK * width, width)))
        owners = dict(
            layer=layer.layer,
            start=start,
            routed_weight_format="bfloat8_b" if ffn.options.routed_bf8 else "bfloat4_b",
            active=entries.tolist(),
            assignments=tokens.tolist(),
            tiles=((count + 31) // 32).sum(1).tolist(),
        )
        print(f"{prefix} routed work " + json.dumps(owners, separators=(",", ":")))
        return ids
    print(
        f"Flash owners layer={layer.layer} active={int(entries.sum())} max_active={int(entries.max())} "
        f"min_load={int(tokens.min())} max_load={int(tokens.max())} tiles={int(((count + 31) // 32).sum())}"
    )


def fixed_stage(mesh, runtime, state, batch, inputs, rank):
    """One fixed slot at depth zero. The trace excludes the link and never serves changing requests."""
    assert len(batch) == 1 and (batch[0].actual_start, batch[0].actual_end) == (0, CHUNK)
    last = runtime.model.layers[-1].layer
    saved = []
    collect = True

    def observe(index, streams):
        layer = runtime.model.layers[index - runtime.model.layers[0].layer]
        if collect and layer.ffn == "moe":
            routing_cost(layer)
        if index == last:
            saved.append(streams)

    def call():
        saved.clear()
        seam = runtime._run(inputs, state, batch, None, None)
        return seam if seam is not None else saved[0]

    runtime._on_layer_hidden = observe
    try:
        reference = call()
        expected = [ttnn.to_torch(t).clone() for t in ttnn.get_device_tensors(reference)]
        collect = False
        del reference
        attach = runtime.model.set_trace_controller
        with TracedStep(mesh, call, attach=attach, detach=lambda: attach(None), compile_runs=0) as trace:
            trace.capture()
            times = []
            for i in range(11):
                start = perf_counter()
                trace.replay()
                times.append((perf_counter() - start) * 1e3)
                if i in (0, 10):
                    for shard, target in zip(ttnn.get_device_tensors(trace.output), expected, strict=True):
                        torch.testing.assert_close(ttnn.to_torch(shard), target, rtol=0, atol=0)
            print(f"Flash fixed F1 rank={rank} median_ms={median(times[1:]):.3f} runs=10 equal=True")
    finally:
        runtime._on_layer_hidden = None
