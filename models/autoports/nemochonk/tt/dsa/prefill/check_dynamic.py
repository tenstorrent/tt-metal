# SPDX-License-Identifier: Apache-2.0
"""Replay mixed partial prompt lengths with independently permuted DSA page tables."""

import argparse
from pathlib import Path

import torch

import ttnn

from ....reference.fp32 import Carry, Checkpoint, snapshot_path, sparse_mqa, write
from ...attention import Attention
from ...gdp.connection import Exchange
from ...gdp.mixer import ProjectionPair
from ...mixer import Mixer
from ...runtime import Runtime
from ..cache import allocate as compressed_cache
from ..cache import pack_index, unpack_index
from ..check import cache_rows, compare, extend, pack_cache, projections, unpack_rows
from .check_pair import ranks
from .stage import allocate


def check(mesh, ckpt, gold, layer, capacity, table_width, prefix, sharing, compressed, own_queries, compact, canonical):
    assert 32 <= capacity <= 2048 and table_width >= 16
    rt = Runtime(mesh, sampler=False)
    exchange = Exchange(mesh).reserve(capacity)
    decode = Mixer(mesh, ckpt, layer, Attention, readers=3)
    pair = ProjectionPair(decode)

    pair.stage.sharing = sharing
    pair.stage.own_queries = own_queries
    pair.stage.compact = compact
    pair.stage.canonical = canonical
    residual = allocate(mesh, capacity * 3, 3072)
    out = allocate(mesh, capacity * 3, 3072)
    meta = rt.zeros(1, 32)
    table = rt.zeros(1, table_width)

    def w(name):
        return ckpt(f"layers.{layer}." + name)

    # Use a different row order in every added scratch window. Repeating
    # identical windows would hide a missed offset on a projection input.
    original = len(gold["input"])
    extended = 2 * capacity > original
    if extended:
        cycles = (2 * capacity - 1) // original
        order = torch.cat([torch.arange(original)] + [torch.randperm(original) for _ in range(cycles)])[: 2 * capacity]
        gold = {key: gold[key][order] for key in ("input", "attention_input")}
    length = prefix + len(gold["input"])
    blocks = (length + 31) // 32
    assert table_width >= blocks
    pages = 1 + torch.randperm(2 * blocks).reshape(2, blocks)
    slots = (pages[:, :, None] * 32 + torch.arange(32)).flatten(1)
    arena = (2 * blocks + 1) * 32
    kv_buf = compressed_cache(mesh, arena // 32, 32) if compressed else allocate(mesh, arena, 512)
    cache = (kv_buf, allocate(mesh, arena, 128), 32)
    _, kv, _, ik, _ = projections(gold["attention_input"], lambda key: w("attention." + key))
    prior = [extend(x, prefix)[:prefix].bfloat16().float() for x in (kv, ik)]
    if prefix or extended:
        carry = Carry(length)
        k, v = prior[0].chunk(2, dim=-1)
        for name, value in (("k", k), ("v", v), ("index", prior[1])):
            carry.append(name, value)
        carry.offset = prefix
        update = sparse_mqa(gold["attention_input"], w, {}, carry)
        gold = dict(gold, attention_output=update, post_attention=write(gold["input"], update, w, "attention"))
    seeded = []
    for tensor, rows in zip(cache[:2], prior):
        values = torch.full((arena, rows.shape[1]), 0.125)
        values[slots[:, :prefix]] = rows
        if tensor.shape[-1] == 272:
            packed = pack_cache(values)
            rt.put(tensor, packed)
            seeded.append(cache_rows(packed))
        else:
            rt.put(tensor, pack_index(values) if tensor.shape[-1] == 128 else values)
            seeded.append(values)
    rt.put(residual, torch.zeros(3 * capacity, 3072))
    ops = {}
    for n in sorted({32, capacity}):
        op, _, update = pair.bind_wide(exchange, residual, out, n, metadata=meta, cache=cache, table=table)
        op()
        ops[n] = (op, update)
    rt.sync()

    def copies():
        rows = []
        for tensor in cache[:2]:
            if tensor.shape[-1] == 272:
                copies = [cache_rows(ttnn.to_torch(t)) for t in ttnn.get_device_tensors(tensor)]
            else:
                copies = ranks(tensor, arena, tensor.shape[-1])
            if tensor.shape[-1] == 128:
                copies = [unpack_index(k) for k in copies]
            rows.append(torch.stack(copies))
        return rows

    before = copies()
    assert all(torch.equal(actual, expected[None].expand_as(actual)) for actual, expected in zip(before, seeded))
    schedule = [
        (capacity, 0, 0, 1),
        (32, 1, 0, 17),
        (capacity, 0, 1, capacity - 1),
        (32, 0, capacity, 0),
        (capacity, 1, 17, capacity - 1),
        (32, 1, capacity + 16, 7),
        (capacity, 0, capacity, capacity),
    ]
    if capacity >= 1024:
        schedule[5:6] = [
            (capacity, 1, capacity + 16, 7),
            (capacity, 0, capacity, 0),
            (capacity, 0, capacity, 513),
        ]
    traces = {}
    try:
        for n, (op, _) in ops.items():
            traces[n] = rt.capture(op)
        for n, lane, start, count in schedule:
            print("capacity", n, "lane", lane, "start", start, "valid", count, flush=True)
            block = torch.full((capacity, 3, 3072), 0.7)
            live = slice(start, start + count)
            block[:count] = gold["input"][live]
            data = torch.zeros((1, 32), dtype=torch.int32)
            data[0, :3] = torch.tensor([prefix + start, lane, count])
            pt = torch.zeros((1, table_width), dtype=torch.int32)
            pt[0, :blocks] = pages[lane]
            rt.put(table, pt)
            rt.put(meta, data)
            rt.put(residual, block.reshape(-1, 3072))
            rt.replay(traces[n])
            rt.sync()
            after = copies()
            written = slots[lane, prefix + start : prefix + start + count]
            untouched = torch.ones(arena, dtype=torch.bool)
            untouched[written] = False
            for name, old, new, expected in zip(("KV", "index key"), before, after, (kv, ik)):
                assert torch.equal(old[:, untouched], new[:, untouched]), "cache write outside valid range"
                assert torch.equal(new, new[:1].expand_as(new))
                if count:
                    got = new[0, written]
                    if got.dtype == torch.uint8:
                        got = unpack_rows(got)
                    assert compare(name, got, expected[live])
            before = after
            if count:
                for name, tensor, total, key in (
                    ("update", ops[n][1], count, "attention_output"),
                    ("residual", out, 3 * count, "post_attention"),
                ):
                    values = ranks(tensor, total, 3072)
                    assert all(torch.equal(v, values[0]) for v in values)
                    assert compare(name, values[0], gold[key][live])
    finally:
        for trace in traces.values():
            rt.release(trace)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("goldens", type=Path)
    p.add_argument("--layers", type=int, nargs="+", default=[5])
    p.add_argument("--capacity", type=int, default=128)
    p.add_argument("--table-width", type=int, default=1024)
    p.add_argument("--prefix", type=int, default=0)
    flags = p.add_mutually_exclusive_group()
    flags.add_argument("--share", type=int, nargs=2, metavar=("QUERIES", "SHARDS"))
    flags.add_argument("--local", action="store_true")
    p.add_argument("--compressed", action="store_true")
    p.add_argument("--own-queries", action="store_true")
    p.add_argument("--canonical", action="store_true")
    p.add_argument("--compact", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(71)
    ckpt = Checkpoint(snapshot_path())
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 4), trace_region_size=64000000, l1_small_size=24576)
    try:
        for idx in a.layers:
            gold = torch.load(a.goldens / f"layer_{idx:02d}.pt", weights_only=True, mmap=True)
            check(
                mesh,
                ckpt,
                gold,
                idx,
                a.capacity,
                a.table_width,
                a.prefix,
                None if a.local else (a.share or "auto"),
                a.compressed,
                a.own_queries,
                a.compact,
                a.canonical,
            )
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
