# SPDX-License-Identifier: Apache-2.0
"""Replay mixed partial prompt lengths with independently permuted DSA page tables."""

import argparse
from pathlib import Path

import torch

import ttnn

from ....reference.fp32 import Checkpoint, snapshot_path
from ...attention import Attention
from ...gdp.connection import Exchange
from ...gdp.mixer import ProjectionPair
from ...mixer import Mixer
from ...runtime import Runtime
from ..check import compare, projections
from .check_pair import ranks
from .stage import allocate


def check(mesh, ckpt, gold, layer, capacity, table_width):
    assert 32 <= capacity <= 256 and table_width >= 16
    rt = Runtime(mesh, sampler=False)
    exchange = Exchange(mesh).reserve(capacity)
    decode = Mixer(mesh, ckpt, layer, Attention, readers=3)
    pair = ProjectionPair(decode)
    residual = allocate(mesh, capacity * 3, 3072)
    out = allocate(mesh, capacity * 3, 3072)
    meta = rt.zeros(1, 32)
    table = rt.zeros(1, table_width)
    pages = 1 + torch.randperm(32).reshape(2, 16)
    slots = (pages[:, :, None] * 32 + torch.arange(32)).flatten(1)
    cache = (allocate(mesh, 33 * 32, 512), allocate(mesh, 33 * 32, 128), 32)
    for tensor in cache[:2]:
        rt.put(tensor, torch.full(tuple(tensor.shape), 0.125))
    rt.put(residual, torch.zeros(3 * capacity, 3072))
    ops = {}
    for n in sorted({32, capacity}):
        op, _, update = pair.bind_wide(exchange, residual, out, n, metadata=meta, cache=cache, table=table)
        op()
        ops[n] = (op, update)
    rt.sync()

    def copies():
        return [torch.stack(ranks(t, 33 * 32, t.shape[-1])) for t in cache[:2]]

    before = copies()
    assert all((t == 0.125).all() for t in before)
    _, kv, _, ik, _ = projections(gold["attention_input"], lambda key: ckpt(f"layers.{layer}.attention." + key))
    schedule = [
        (capacity, 0, 0, 1),
        (32, 1, 0, 17),
        (capacity, 0, 1, capacity - 1),
        (32, 0, capacity, 0),
        (capacity, 1, 17, capacity - 1),
        (32, 1, capacity + 16, 7),
        (capacity, 0, capacity, capacity),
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
            data[0, :3] = torch.tensor([start, lane, count])
            pt = torch.zeros((1, table_width), dtype=torch.int32)
            pt[0, :16] = pages[lane]
            rt.put(table, pt)
            rt.put(meta, data)
            rt.put(residual, block.reshape(-1, 3072))
            rt.replay(traces[n])
            rt.sync()
            after = copies()
            written = slots[lane, live]
            untouched = torch.ones(33 * 32, dtype=torch.bool)
            untouched[written] = False
            for name, old, new, expected in zip(("KV", "index key"), before, after, (kv, ik)):
                assert torch.equal(old[:, untouched], new[:, untouched]), "cache write outside valid range"
                assert torch.equal(new, new[:1].expand_as(new))
                if count:
                    assert compare(name, new[0, written], expected[live])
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
    a = p.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(71)
    ckpt = Checkpoint(snapshot_path())
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 4), trace_region_size=64000000, l1_small_size=24576)
    try:
        for idx in a.layers:
            gold = torch.load(a.goldens / f"layer_{idx:02d}.pt", weights_only=True, mmap=True)
            check(mesh, ckpt, gold, idx, a.capacity, a.table_width)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
