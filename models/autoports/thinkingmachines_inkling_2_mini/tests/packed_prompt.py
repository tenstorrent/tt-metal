# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Replay cold prompts independently and together with disjoint shuffled physical pages."""

import argparse
import logging
from time import perf_counter

import torch

import ttnn

from ..reference.weights import Checkpoint
from ..serving.launch import CHECKPOINT
from ..tt.decoder.graph import Backbone, Plan, cache_pages
from ..tt.decoder.variants import schedule
from ..tt.hybrid_layout import BUFFER_COUNT, GROUPS, VISIT_COUNT
from ..tt.wide.segments import capacity
from ..tt.wide.sequence import Sequence

CONTEXT = 4096
CASES = (
    [128, 128],
    [128] * 16,
    [127, 1, 125, 122],
    [257, 511, 33],
    [129, 127, 1664],
    [123, 125, 126, 127, 128, 67, 129],
    [128] * 16,
)


MIXED_LENGTHS = [128] * 7 + [256] + [128] * 8
# Each cold/packed pair uses separate physical pages. Count the complete
# prefix of the resumed user and all three possible feedback tokens.
PAGES = max(sum(capacity(n + 3) // 128 for n in lengths) for lengths in (*CASES, MIXED_LENGTHS))
BLOCKS = 1 + 2 * PAGES * GROUPS


def tables(lengths, gen):
    assert sum(capacity(n + 3) // 128 for n in lengths) <= PAGES
    ids = torch.randperm(BLOCKS - 1, generator=gen, dtype=torch.int32).add_(1)
    x = torch.zeros(2, len(lengths), GROUPS, CONTEXT // 128, dtype=torch.int32)
    for i, n in enumerate(lengths):
        count = capacity(n + 3) // 128
        size = 2 * GROUPS * count
        x[:, i, :, :count] = ids[:size].view(2, GROUPS, count)
        ids = ids[size:]
    return x


def poison_history(mesh, store):
    """Fill both layouts before dispatch. Cold starts must never consume these values."""
    for bank in store:
        for tensor in bank:
            dtype = torch.float32 if tensor.dtype == ttnn.float32 else torch.bfloat16
            data = torch.full(tuple(tensor.shape), torch.nan, dtype=dtype)
            host = ttnn.from_torch(
                data, dtype=tensor.dtype, layout=tensor.layout, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)
            )
            ttnn.copy_host_to_device_tensor(host, tensor)
            ttnn.synchronize_device(mesh)


def compare_pages(store, tables, lengths, poison):
    """Compare all live cache words. Old values in inactive ring slots need not agree."""

    def read(tensor):
        for device in ttnn.get_device_tensors(tensor):
            yield ttnn.to_torch(device).contiguous()

    indices = []
    active = []
    for i, n in enumerate(lengths):
        count = capacity(n) // 128
        indices.append(tables[:, i, :, :count])
        active.extend([128] * (count - 1) + [(n - 1) % 128 + 1])
    index = torch.cat(indices, dim=-1).flatten(1).long()
    counts = torch.tensor(active).repeat(GROUPS)
    kv_rows = torch.arange(128)[None, :] < counts[:, None]
    # Each slot is live iff written at least once on this page.
    ring = torch.arange(3)[None, :] < counts[:, None]

    for bank, items in enumerate(store):
        for part, tensor in enumerate(items):
            for rank, host in enumerate(read(tensor)):
                if part == 1:
                    view = host.reshape(BLOCKS, -1, 128, 128).transpose(1, 2)
                    valid = kv_rows
                else:
                    view = host.reshape(BLOCKS, -1, 3, host.shape[-1]).transpose(1, 2)
                    valid = ring
                if poison:
                    for ids in index:
                        inactive = view.index_select(0, ids)[~valid]
                        if not torch.isnan(inactive).all():
                            raise AssertionError(("invalid history overwritten", bank, part, rank))
                        if part == 1 and not torch.isnan(inactive.view(torch.float16)).all():
                            raise AssertionError(("invalid FP16 padding", bank, rank))
                if host.dtype == torch.bfloat16:
                    view = view.view(torch.int16)
                x, y = (view.index_select(0, ids)[valid] for ids in index)
                if not torch.equal(x, y):
                    print("cache mismatch", bank, part, rank, "count", int((x != y).sum()), flush=True)
                    torch.testing.assert_close(x, y, atol=0, rtol=0)
    print("cache exact", len(active), "pages per group, all ranks and visits", flush=True)


def trial(net, store, seq, narrow, decode, lengths, gen, poison):
    mesh = net.mesh
    rows = len(lengths)
    pages = tables(lengths, gen)
    ids = torch.randint(0, 150000, (rows, max(lengths)), dtype=torch.int32, generator=gen)
    single = seq.packed_logits[1]
    print("checking lengths", lengths, flush=True)
    if poison:
        poison_history(mesh, store)
    ttnn.synchronize_device(mesh)
    t0 = perf_counter()
    reference = torch.cat([seq.forward(ids[i, :n], 0, pages[0, i], narrow, single) for i, n in enumerate(lengths)])
    solo = perf_counter() - t0
    t1 = perf_counter()
    output = seq.forward_packed(ids, lengths, pages[1])
    joint = perf_counter() - t1
    print(
        "packed",
        sum(map(capacity, lengths)),
        "users",
        rows,
        "solo_s",
        round(solo, 6),
        "joint_s",
        round(joint, 6),
        "changed",
        int((reference != output).sum()),
        "max",
        float((output - reference).abs().max()),
        flush=True,
    )
    compare_pages(store, pages, lengths, poison)
    assert torch.isfinite(output).all()
    torch.testing.assert_close(output, reference, atol=0, rtol=0)
    for i in range(3):
        actual = []
        for table in pages:
            decode.update(output.argmax(-1).int(), torch.tensor(lengths, dtype=torch.int32) + i, table)
            decode.execute()
            actual.append(net.tail.to_host(decode.logits)[:rows].clone())
        torch.testing.assert_close(*actual, rtol=0, atol=0)
        assert torch.isfinite(actual[0]).all()
        output = actual[0]
    print("all logits and three feedback steps exact", flush=True)


def mixed(net, store, seq, narrow, gen, poison):
    lengths = MIXED_LENGTHS
    starts = [0] * 7 + [128] + [0] * 8
    pages = tables(lengths, gen)
    tokens = torch.randint(0, 150000, (16, 256), dtype=torch.int32, generator=gen)
    single = seq.packed_logits[1]
    if poison:
        poison_history(net.mesh, store)
    expected = torch.cat([seq.forward(tokens[i, :n], 0, pages[0, i], narrow, single) for i, n in enumerate(lengths)])
    seq.forward(tokens[7, :128], 0, pages[1, 7], narrow, single)
    actual = seq.forward_batch(tokens, starts, lengths, pages[1], narrow, single)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    compare_pages(store, pages, lengths, poison)
    print("mixed order and resume exact", flush=True)


def check(mesh, variant, poison):
    net = Backbone(mesh, Checkpoint(CHECKPOINT), scaled=True, direct=True, paired="INK_LOW_REL" in variant)
    store = [cache_pages(mesh, BLOCKS, variant=variant, visit=i * GROUPS) for i in range(BUFFER_COUNT)]
    cache = [store[i // GROUPS] for i in range(VISIT_COUNT)]
    opts = dict(context=CONTEXT, variant=schedule(variant, 16), hybrid=True)
    seq = Sequence(net, cache, widths=(32, 64, 128, 256, 512, 1024, 2048), **opts)
    narrow = Plan(net, cache, 16, chunk=True, **opts)
    decode = Plan(net, cache, 16, **opts)
    gen = torch.Generator().manual_seed(7712)
    try:
        for plan in (narrow, decode):
            plan.update(torch.zeros(1, dtype=torch.int32), torch.zeros(1, dtype=torch.int32), tables([1], gen)[0])
            plan.eager(project=plan is decode)
        seq.warm(BLOCKS)
        ttnn.synchronize_device(mesh)
        seq.capture()
        narrow.capture(project=False)
        decode.capture()
        for lengths in CASES:
            trial(net, store, seq, narrow, decode, lengths, gen, poison)
        mixed(net, store, seq, narrow, gen, poison)
    finally:
        seq.close()
        narrow.close()
        decode.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", nargs="+", required=True)
    parser.add_argument("--poison", action="store_true")
    args = parser.parse_args()
    assert "INK_PACK_PROMPTS" in args.variant
    logging.basicConfig(level=logging.INFO)
    torch.set_num_threads(4)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4), l1_small_size=24576, worker_l1_size=1368 * 1024, trace_region_size=256 << 20
    )
    try:
        check(mesh, args.variant, args.poison)
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
