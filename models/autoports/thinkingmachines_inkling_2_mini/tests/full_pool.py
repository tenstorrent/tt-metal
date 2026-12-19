# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Exercise candidate 1M page layouts with every generator and sampler trace."""

import argparse
import logging
from copy import copy
from types import SimpleNamespace
from unittest.mock import patch

import torch

import ttnn

from ..reference.weights import Checkpoint
from ..serving.launch import CHECKPOINT
from ..tt import generator
from ..tt.configuration import TRACE_BYTES
from ..tt.decoder.graph import Backbone, cache_pages
from ..tt.decoder.planes import split_qkv
from ..tt.decoder.variants import VARIANTS, cache_planes, float_history, small_l1_bytes, worker_l1_bytes
from ..tt.hybrid import Inkling2ForCausalLM
from ..tt.hybrid_layout import BLOCK, BUFFER_COUNT, GROUPS, VISIT_COUNT
from ..tt.moe.planes import configure
from .accuracy import DATASETS, measure
from .hybrid_size import BATCH, BLOCKS, CONTEXT, PAYLOAD
from .hybrid_wide import BUCKETS, WIDTHS, feedback, memory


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


def check_extra_widths(model, widths):
    """Replay from a partial page with the same models, pages and traced decoders."""
    from time import perf_counter

    g = model.generator
    baseline = copy(g.sequence)
    baseline.widths = WIDTHS
    start = 37
    checks = list(widths)
    if 736 in widths:
        # Exercise combinations selected by the table, as well as each
        # isolated trace. Deliberately cross a partial physical page.
        checks.extend([480, 960, 1472, 1984])
    for width in checks:
        end = start + width - 9
        tokens = torch.arange(end + 1, dtype=torch.int32)
        count = (end + BLOCK) // BLOCK
        tables = torch.zeros(1, GROUPS, CONTEXT // BLOCK, dtype=torch.int32)
        tables[0, :, :count] = torch.arange(1, GROUPS * count + 1, dtype=torch.int32).view(GROUPS, count)
        results = []
        for seq in (baseline, g.sequence):
            seq.forward(tokens[:start], 0, tables[0], g.prefill_plan, g.prefill_out)
            begin = perf_counter()
            final = seq.forward(tokens[start:end], start, tables[0], g.prefill_plan, g.prefill_out).clone()
            elapsed = perf_counter() - begin
            following = g.decode(tokens[None, end:], torch.tensor([end], dtype=torch.int32), tables, trace=True).clone()
            assert torch.isfinite(final).all() and torch.isfinite(following).all()
            results.append((final, following, elapsed))
        for i in (0, 1):
            torch.testing.assert_close(results[0][i], results[1][i], rtol=0, atol=0)
        print("width suffix exact", width, "base_s", results[0][2], "combined_s", results[1][2], flush=True)


def run(mesh, flags, extra=(), datasets=()):
    widths = tuple(sorted((*WIDTHS, *extra)))
    assert len(set(widths)) == len(widths) and set(WIDTHS).issubset(widths)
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
    configure(net, ckpt, 8 if "INK_ROUTE_SUM" in flags else 1, signs="INK_ROUTE_SIGNS" in flags)
    if "INK_HALF_MLP" in flags:
        from ..tt.moe.input_format import configure as configure_half

        configure_half(net, ckpt)
    weights, _ = memory(mesh, "weights")
    model = Inkling2ForCausalLM(generator.Generator(mesh, CHECKPOINT, BATCH, CONTEXT, model=net))
    payload = 0
    physical = []

    def bank(device, count, *, variant, visit):
        nonlocal payload
        assert count == BLOCKS and len(physical) < BUFFER_COUNT
        assert visit == len(physical) * GROUPS and variant == flags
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
        with (
            patch.object(generator, "SERVING_VARIANT", flags),
            patch.object(generator, "cache_pages", bank),
            patch.object(generator, "PROMPT_WIDTHS", widths),
        ):
            cache = model.allocate_kv_cache_per_layer(specs)
        assert len(physical) == BUFFER_COUNT and len(cache) == VISIT_COUNT
        assert all(page is physical[i // GROUPS] for i, page in enumerate(cache))
        assert tuple(model.generator.decode_plans) == BUCKETS and model.generator.sequence.widths == widths
        assert tuple(w for w in model.generator.sequence.widths if w not in extra) == WIDTHS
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
        if extra:
            check_extra_widths(model, extra)
        assert memory(mesh, "replayed") == baseline
        print("Full 1M pool feedback passed", flush=True)
        if datasets:
            args = SimpleNamespace(context=CONTEXT, hybrid=True, datasets=datasets, save=False, resume=True)
            measure(model, cache, args, BLOCKS)
            assert memory(mesh, "scored") == baseline
    finally:
        model.release_persistent_capture()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", nargs="+", required=True, choices=VARIANTS)
    parser.add_argument(
        "--extra-widths", type=int, choices=(96, 160, 192, 224, 384, 736, 768, 1536), nargs="+", default=()
    )
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=())
    args = parser.parse_args()
    flags = tuple(args.variant)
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
        run(mesh, flags, tuple(args.extra_widths), args.datasets)
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
