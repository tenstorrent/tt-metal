# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Exercise candidate 1M page layouts with every generator and sampler trace."""

import argparse
import logging
from unittest.mock import patch

import torch

import ttnn

from ..reference.weights import Checkpoint
from ..serving.launch import CHECKPOINT
from ..tt import generator
from ..tt.decoder.graph import Backbone, cache_pages
from ..tt.decoder.planes import split_qkv
from ..tt.decoder.variants import VARIANTS, cache_planes, float_history, small_l1_bytes, worker_l1_bytes
from ..tt.hybrid import Inkling2ForCausalLM
from ..tt.hybrid_layout import BLOCK, BUFFER_COUNT, GROUPS, VISIT_COUNT
from ..tt.moe.planes import configure
from .hybrid_size import BATCH, BLOCKS, CONTEXT, PAYLOAD
from .hybrid_wide import BUCKETS, WIDTHS, feedback, memory

TRACE_BYTES = 128 << 20


def check_pack(model):
    """Compare cold 128-token requests and the first step on their next pages."""
    from time import perf_counter

    g = model.generator
    tokens = torch.arange(BATCH * 129, dtype=torch.int32).view(BATCH, 129)
    pages = torch.zeros(BATCH, GROUPS, CONTEXT // BLOCK, dtype=torch.int32)
    pages[:, :, :2] = torch.arange(1, 1 + BATCH * GROUPS * 2, dtype=torch.int32).view(BATCH, GROUPS, 2)
    start = perf_counter()
    solo = [
        g.sequence.forward(t[:128], 0, p, g.prefill_plan, g.prefill_out).clone()
        for t, p in zip(tokens, pages, strict=True)
    ]
    serial_time = perf_counter() - start
    expected = torch.cat(solo)
    assert expected.shape == (BATCH, generator.VOCAB) and torch.isfinite(expected).all()
    positions = torch.full((BATCH,), 128, dtype=torch.int32)
    follow = g.decode(tokens[:, 128:], positions, pages, trace=True).clone()
    assert torch.isfinite(follow).all()
    start = perf_counter()
    actual = g.sequence.forward_batch(tokens, [0] * BATCH, [128] * BATCH, pages, g.prefill_plan, g.prefill_out)
    elapsed = perf_counter() - start
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(g.decode(tokens[:, 128:], positions, pages, trace=True), follow, rtol=0, atol=0)
    print("pack next exact", BATCH, 128, "serial_s", serial_time, "packed_s", elapsed, flush=True)


def run(mesh, flags):
    ckpt = Checkpoint(CHECKPOINT)
    net = Backbone(mesh, ckpt, scaled=True, direct=True, paired="INK_LOW_REL" in flags, signs="INK_TP_SIGNS" in flags)
    split_qkv(
        net,
        ckpt,
        1,
        full_depth=True,
        half="INK_HALF_QKV" in flags,
        signs="INK_QKV_SIGNS" in flags,
        half_wo="INK_HALF_WO" in flags,
    )
    configure(net, ckpt, 8 if "INK_ROUTE_SUM" in flags else 1)
    if "INK_HALF_MLP" in flags:
        from ..tt.moe.input_format import configure as configure_half

        configure_half(net, ckpt)
    weights, _ = memory(mesh, "weights")
    model = Inkling2ForCausalLM(generator.Generator(mesh, CHECKPOINT, BATCH, CONTEXT, model=net))
    payload = 0
    physical = []

    def bank(device, count):
        nonlocal payload
        assert count == BLOCKS and len(physical) < BUFFER_COUNT
        visit = len(physical) * GROUPS
        planes = cache_planes(flags, visit)
        raw_bytes = 12 * 128 * (4 if float_history(flags) else 2)
        payload += count * (raw_bytes + planes * 128 * 128 * 2 + 2 * 3 * 2304 * 4)
        page = cache_pages(device, count, variant=flags, visit=visit)
        assert page[1].shape[0] == planes * count
        physical.append(page)
        return page

    try:
        specs = [((BLOCKS, 2, BLOCK, 128), torch.bfloat16, i // GROUPS) for i in range(VISIT_COUNT)]
        # Interpose only on construction. Warmup, sampling and replay
        # use the same plan objects and methods as the hybrid adapter.
        with patch.object(generator, "SERVING_VARIANT", flags), patch.object(generator, "cache_pages", bank):
            cache = model.allocate_kv_cache_per_layer(specs)
        assert len(physical) == BUFFER_COUNT and len(cache) == VISIT_COUNT
        assert all(page is physical[i // GROUPS] for i, page in enumerate(cache))
        assert tuple(model.generator.decode_plans) == BUCKETS and model.generator.sequence.widths == WIDTHS
        allocated, _ = memory(mesh, "plans")
        print("payload", payload, "plans", allocated - weights - payload, flush=True)
        assert payload >= PAYLOAD and allocated >= weights + payload
        model.warmup_model_prefill(kv_cache=cache, can_sample_on_device=False, enable_trace=False)
        memory(mesh, "prefill")
        for trace in (False, True):
            model.warmup_model_decode(
                kv_cache=cache, max_batch_size=BATCH, num_blocks=BLOCKS, can_sample_on_device=True, enable_trace=trace
            )
            baseline = memory(mesh, "captured" if trace else "eager")
        assert 0 < baseline[1] <= TRACE_BYTES
        assert len(model.async_decode.traces) == 2 * len(BUCKETS)
        for rows in BUCKETS:
            feedback(model, rows)
        if "INK_PACK_PROMPTS" in flags:
            check_pack(model)
        assert memory(mesh, "replayed") == baseline
        print("Full 1M pool feedback passed", flush=True)
    finally:
        model.release_persistent_capture()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", nargs="+", required=True, choices=VARIANTS)
    flags = tuple(parser.parse_args().variant)
    logging.basicConfig(level=logging.INFO)
    torch.set_num_threads(4)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        l1_small_size=small_l1_bytes(flags),
        worker_l1_size=worker_l1_bytes(flags),
        trace_region_size=TRACE_BYTES,
    )
    try:
        run(mesh, flags)
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
