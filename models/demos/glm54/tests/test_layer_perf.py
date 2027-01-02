# SPDX-FileCopyrightText: © 2027 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Where the time of one GLM-5.4 layer pass goes: each part of layer 26 as its own trace on the 8x4 mesh.

    GLM54_HF_MODEL=... [GLM54_CACHE=<folder>] pytest models/demos/glm54/tests/test_layer_perf.py -s

One decode token, and one prefill chunk, at the end of caches of different lengths. A trace has a fixed cost, so the time of a
part comes from two traces, with the part ``n`` and ``2 * n`` times: the difference divided by ``n``, each the mean of
``REPLAYS`` blocking replays. It is a measurement without a limit: the test fails only if a part does not run.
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
from models.demos.glm54.tt.functional_decoder import (
    TILE,
    CacheLayout,
    DecodeInputs,
    FunctionalLayer,
    PrefillInputs,
    copied,
)

MODEL, CACHE = os.environ.get("GLM54_HF_MODEL"), os.environ.get("GLM54_CACHE")
LAYER, REPLAYS = 26, 10


@pytest.mark.skipif(MODEL is None, reason="GLM54_HF_MODEL is not set")
@pytest.mark.parametrize("max_seq", [1024, 32768, 1048576])
@pytest.mark.parametrize(
    "mesh_device, device_params",
    [pytest.param((8, 4), mesh_device_params(8, 4, trace_region_size=200_000_000), id="8x4")],
    indirect=True,
)
@pytest.mark.parametrize(
    "tokens", [1, 8, 32, 1024, 8192], ids=["decode", "decode8", "decode32", "prefill", "prefill8k"]
)  # decode: the users
def test_parts(mesh_device, tokens, max_seq):
    torch.manual_seed(0)  # the choice of the experts sets the time
    checkpoint = Checkpoint(MODEL)
    cfg, cache = checkpoint.cfg, None if CACHE is None else Path(CACHE) / f"layer{LAYER:02d}"
    decode = tokens <= TILE
    users, chunk = (tokens, 1024) if decode else (1, tokens)
    if chunk > max_seq or users * max_seq > 2**20:
        pytest.skip("the cache is shorter than the chunk, or the caches are too large")
    layout = CacheLayout(32, max_seq, chunk // 32)
    weights = checkpoint.lazy_layer(LAYER)
    layer = FunctionalLayer(mesh_device, cfg, LAYER, weights, layout=layout, users=users, cache=cache)
    kind = DecodeInputs if decode else PrefillInputs
    step = kind.build(mesh_device, cfg, [max_seq - chunk] * users if decode else max_seq - chunk, layout)
    random = lambda *shape: copied(torch.randn(*shape) * 0.1, mesh_device)
    x, q_latent = random(1, 1, tokens, cfg.hidden_size), random(1, 1, tokens, cfg.q_lora_rank)
    q, experts = random(1, cfg.num_attention_heads, tokens, cfg.kvpe_dim), cfg.n_routed_experts // layer.chips
    layer.forward(x, step)
    both, partial = layer.linear(x, layer.down), ttnn.typecast(x, ttnn.float32)
    small, row = random(1, 1, tokens, cfg.qk_rope_head_dim), random(1, 1, tokens, cfg.kvpe_dim)
    attend = lambda: layer._attend_decode(q, [(layer.cache[0], step.mask)])
    if not decode:
        attend = lambda: layer._attend_prefill(q[:, : layer.heads], step, 0)
    parts = {
        "pass, cycle 0": lambda: layer.forward(x, step, 0),
        "pass, cycle 1": lambda: layer.forward(x, step, 1),
        "attention, cycle 0": lambda: layer._attention(x, step, 0, None),
        "down projection": lambda: layer.linear(x, layer.down),
        "rotation": lambda: layer.rotate(small, step),
        "cache write": lambda: layer.write(layer.cache[0], row, step, layout),
        "gather of the latents": lambda: layer.gather(both, dim=3),
        "gather of the queries": lambda: layer.gather(q[:, : layer.heads], dim=1),
        "attend the cache": attend,
        "sum over the chips": lambda: layer.sum(partial),
        "layer norm": lambda: layer.norm(x, layer.attn_norm, cfg.rms_norm_eps),
        "shared expert": lambda: layer._swiglu(x, layer.mlp),
        "router and experts": lambda: layer._experts(x, step),
        "router": lambda: layer.router.forward(x, dense_only=True, prefill=not decode),
    }
    if layer.indexer is not None:
        parts["indexer"] = lambda: layer.indexer.forward(x, q_latent, step)
    label = (f"decode of {users}" if users > 1 else "decode") if decode else f"prefill of {tokens}"

    def replay(part, times: int) -> float:
        """Seconds of a trace with the part ``times`` times"""
        trace = ttnn.begin_trace_capture(mesh_device, cq_id=0)
        for _ in range(times):
            part()
        ttnn.end_trace_capture(mesh_device, trace, cq_id=0)
        ttnn.execute_trace(mesh_device, trace, cq_id=0, blocking=True)
        start = time.perf_counter()
        for _ in range(REPLAYS):
            ttnn.execute_trace(mesh_device, trace, cq_id=0, blocking=True)
        seconds = (time.perf_counter() - start) / REPLAYS
        ttnn.release_trace(mesh_device, trace)
        return seconds

    for name, part in parts.items():
        part()
        times = 16 if decode and "pass" not in name else 3
        seconds = (replay(part, 2 * times) - replay(part, times)) / times
        logger.info(f"GLM54_PERF {label} {max_seq} | {name} | {seconds * 1e6:.0f} us")
