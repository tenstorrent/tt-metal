# SPDX-FileCopyrightText: © 2027 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Where the time of one GLM-5.4 decode pass goes: each part of layer 26 as its own trace on the 8x4 mesh.

    GLM54_HF_MODEL=... [GLM54_CACHE=<folder>] pytest models/demos/glm54/tests/test_layer_perf.py -s

The time of a part is the mean of ``REPLAYS`` blocking replays minus that of a trace with one small op. It is a measurement
without a limit: the test fails only if a part does not run.
"""

import os
import time
from pathlib import Path

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.glm53_flash.tt.mesh import mesh_device_params
from models.demos.glm54.reference.weights import Checkpoint
from models.demos.glm54.tt.functional_decoder import CacheLayout, FunctionalLayer, StepInputs, copied, split

MODEL, CACHE = os.environ.get("GLM54_HF_MODEL"), os.environ.get("GLM54_CACHE")
LAYER, REPLAYS = 26, 50


@pytest.mark.skipif(MODEL is None, reason="GLM54_HF_MODEL is not set")
@pytest.mark.parametrize("max_seq", [1024, 32768, 1048576])
@pytest.mark.parametrize(
    "mesh_device, device_params",
    [pytest.param((8, 4), mesh_device_params(8, 4, trace_region_size=100_000_000), id="8x4")],
    indirect=True,
)
def test_decode_parts(mesh_device, max_seq):
    checkpoint = Checkpoint(MODEL)
    cfg, cache = checkpoint.cfg, None if CACHE is None else Path(CACHE) / f"layer{LAYER:02d}"
    layout = CacheLayout(32, max_seq)
    layer = FunctionalLayer(mesh_device, cfg, LAYER, checkpoint.lazy_layer(LAYER), layout=layout, cache=cache)
    step = StepInputs.build(mesh_device, cfg, max_seq - 32, 1, layout)
    x = copied(torch.randn(1, 1, 1, cfg.hidden_size) * 0.1, mesh_device)
    layer.forward(x, step)
    both = layer.linear(x, layer.down)
    q_latent = copied(torch.randn(1, 1, 1, cfg.q_lora_rank), mesh_device)
    partial = ttnn.typecast(x, ttnn.float32)
    _, _, whole = layer.router.forward(x, dense_only=True)
    routing = layer.local(ttnn.permute(whole, (0, 3, 2, 1)), dim=1)
    row = copied(torch.randn(1, 1, 1, cfg.kvpe_dim), mesh_device)
    experts = cfg.n_routed_experts // layer.chips
    q = copied(torch.randn(1, cfg.num_attention_heads, 1, cfg.kvpe_dim), mesh_device)
    y = layer._sparse_experts(x, routing, experts, 1)
    parts = {
        "one small op": lambda: ttnn.add(x, x),
        "pass, cycle 0": lambda: layer.forward(x, step, 0),
        "pass, cycle 1": lambda: layer.forward(x, step, 1),
        "attention, cycle 0": lambda: layer._attention(x, step, 0, None),
        "  down projection": lambda: layer.linear(x, layer.down),
        "  gather of the latents": lambda: layer.gather(both, dim=3),
        "  cache write": lambda: layer.write(layer.cache[0], row, step, layout),
        "  sum over the chips": lambda: layer.sum(partial),
        "  attend the cache": lambda: layer._attend(q, [(layer.cache[0], step.mask)]),
        "router": lambda: layer.router.forward(x, dense_only=True),
        "shared expert": lambda: layer._swiglu(x, layer.mlp),
        "routed experts": lambda: layer._sparse_experts(x, routing, experts, 1),
        "  part of the routing": lambda: layer.local(ttnn.permute(whole, (0, 3, 2, 1)), dim=1),
        "  weighted sum": lambda: ttnn.sum(ttnn.multiply(y, routing, dtype=ttnn.float32), dim=1, keepdim=True),
        "layer norm": lambda: layer.norm(x, layer.attn_norm, cfg.rms_norm_eps),
        "  split into heads": lambda: layer.split_heads(layer.linear(q_latent, layer.q_b), layer.heads),
        "  rotation": lambda: layer.rotate(q[:, :2, :, 512:], step),
        "  gather of the queries": lambda: layer.gather(q[:, :2], dim=1),
        "  part of the heads": lambda: layer.local(q, dim=1),
    }
    if layer.indexer is not None:
        parts["  indexer"] = lambda: layer.indexer.forward(x, q_latent, step)
        scores = split(torch.randn(1, 1, 1, max_seq), mesh_device, 3, layout=ttnn.ROW_MAJOR_LAYOUT)
        parts["    the best of all chips"] = lambda: layer.indexer._keep_best(scores)

    def measure(part) -> float:
        part()
        trace = ttnn.begin_trace_capture(mesh_device, cq_id=0)
        kept = part()
        ttnn.end_trace_capture(mesh_device, trace, cq_id=0)
        ttnn.execute_trace(mesh_device, trace, cq_id=0, blocking=True)
        start = time.perf_counter()
        for _ in range(REPLAYS):
            ttnn.execute_trace(mesh_device, trace, cq_id=0, blocking=True)
        seconds = (time.perf_counter() - start) / REPLAYS
        ttnn.release_trace(mesh_device, trace)
        del kept
        return seconds * 1e6

    times = {name: measure(part) for name, part in parts.items()}
    base = times.pop("one small op")
    logger.info(f"GLM54_PERF cache of {max_seq} tokens; a trace with one small op takes {base:.0f} us (subtracted)")
    for name, value in times.items():
        logger.info(f"GLM54_PERF {max_seq} | {name} | {value - base:.0f} us")
