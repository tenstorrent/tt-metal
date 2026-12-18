# SPDX-License-Identifier: Apache-2.0
"""Compare complete DSA prompt launches against equivalent four-head windows."""

import argparse
import statistics
import time
from pathlib import Path

import torch

import ttnn

from ....reference.fp32 import Checkpoint, snapshot_path
from ...attention import Attention
from ...gdp.connection import Exchange
from ...gdp.mixer import WINDOW, ProjectionPair
from ...mixer import Mixer
from ...runtime import Runtime
from ..check import extend, projections
from .stage import allocate


@torch.inference_mode()
def check(mesh, ckpt, args):
    torch.manual_seed(79)
    rt = Runtime(mesh, sampler=False)
    gold = torch.load(args.goldens / f"layer_{args.layer:02d}.pt", weights_only=True, mmap=True)
    rows = args.rows
    assert rows >= WINDOW and rows % WINDOW == 0
    capacity = max(32768, max(args.prefix) + rows)
    blocks = (capacity + 31) // 32
    table = rt.zeros(1, 32 * ((blocks + 31) // 32))
    pages = 1 + torch.randperm(blocks)
    pt = torch.zeros((1, table.shape[-1]), dtype=torch.int32)
    pt[0, :blocks] = pages
    rt.put(table, pt)
    slots = (pages[:, None] * 32 + torch.arange(32)).flatten()
    meta = rt.zeros(1, 32)
    layer = Mixer(mesh, ckpt, args.layer, Attention, readers=3)
    exchange = Exchange(mesh, links=2).reserve(rows)
    original = len(gold["input"])
    order = torch.cat([torch.randperm(original) for _ in range((rows + original - 1) // original)])[:rows]
    input_rows = gold["input"][order].flatten(0, 1)
    _, kv, _, ik, _ = projections(gold["attention_input"], lambda key: ckpt(f"layers.{args.layer}.attention." + key))
    arena = (blocks + 1) * 32

    def setup(n, control):
        pair = ProjectionPair(layer)
        if control:
            pair.stage.own_queries = False
            pair.stage.paired = False
            pair.stage.full_stripe = False
            pair.stage.compact = False
            pair.stage.direct = False
        src, dst = [allocate(mesh, 3 * n, 3072) for _ in range(2)]
        cache = allocate(mesh, arena, 512), allocate(mesh, arena, 128), 32
        rt.put(src, input_rows[: 3 * n])
        run, _, update = pair.bind_wide(exchange, src, dst, n, metadata=meta, cache=cache, table=table)
        return src, dst, cache, run, update

    variants = [setup(WINDOW, True), setup(rows, False)]
    for index, x in enumerate((kv, ik)):
        data = torch.full((arena, x.shape[1]), 0.125, dtype=torch.bfloat16)
        data[slots] = extend(x, len(slots)).bfloat16()
        for _, _, cache, _, _ in variants:
            rt.put(cache[index], data)
    for _, _, _, op, _ in variants:
        op()
    rt.sync()

    def set_input(start, count):
        value = torch.zeros(1, 32, dtype=torch.int32)
        value[0, :3] = torch.tensor([start, 0, count])
        rt.put(meta, value)

    def outputs(i, count):
        _, dst, _, _, update = variants[i]
        out = []
        for tensor, n in ((dst, 3 * count), (update, count)):
            values = [ttnn.to_torch(t)[:n].clone() for t in ttnn.get_device_tensors(tensor)]
            assert torch.isfinite(values[0]).all()
            assert all(torch.equal(values[0], v) for v in values[1:])
            out.append(values[0])
        return out

    traces = []
    try:
        for _, _, _, op, _ in variants:
            traces.append(rt.capture(op))
        for prefix in args.prefix:
            for valid in sorted({0, 1, min(rows, 513), rows - 7, rows}):
                set_input(prefix, valid)
                rt.replay(traces[1])
                rt.sync()
                whole = outputs(1, valid)
                for offset in range(0, valid, WINDOW):
                    count = min(WINDOW, valid - offset)
                    set_input(prefix + offset, count)
                    rt.put(variants[0][0], input_rows[3 * offset : 3 * (offset + WINDOW)])
                    rt.replay(traces[0])
                    rt.sync()
                    for full, small, scale in zip(whole, outputs(0, count), (3, 1)):
                        expected = full[scale * offset : scale * (offset + count)]
                        assert torch.equal(expected, small), (
                            prefix,
                            valid,
                            offset,
                            scale,
                            (expected - small).abs().max(),
                        )
                print("identical update and residual", rows, prefix, valid, flush=True)
            for index in range(2):
                control, full = (ttnn.get_device_tensors(v[2][index]) for v in variants)
                assert all(torch.equal(ttnn.to_torch(a), ttnn.to_torch(b)) for a, b in zip(full, control))
            print("identical caches", rows, prefix, flush=True)

            for i, n in enumerate((WINDOW, rows)):
                set_input(prefix, n)
                rt.put(variants[i][0], input_rows[: 3 * n])
                rt.sync()
                times = []
                for _ in range(4):
                    begin = time.perf_counter()
                    for _ in range(3):
                        rt.replay(traces[i])
                    rt.sync()
                    times.append((time.perf_counter() - begin) * 1e6 / 3)
                duration = statistics.median(times[1:])
                name = "candidate" if i else "control"
                print(f"{name} DSA {n} rows prefix {prefix} {duration:.3f} us, {duration/n:.3f} us/token", flush=True)
    finally:
        for trace in traces:
            rt.release(trace)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("goldens", type=Path)
    p.add_argument("--rows", type=int, default=2048)
    p.add_argument("--layer", type=int, default=5)
    p.add_argument("--prefix", type=int, nargs="+", default=[2027, 30720])
    args = p.parse_args()
    torch.set_num_threads(4)
    ckpt = Checkpoint(snapshot_path())
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 4), trace_region_size=64000000, l1_small_size=24576)
    try:
        check(mesh, ckpt, args)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
