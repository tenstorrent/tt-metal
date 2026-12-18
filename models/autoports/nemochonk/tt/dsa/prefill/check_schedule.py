# SPDX-License-Identifier: Apache-2.0
"""Check DSA state and updates with one trace versus per-layer synchronization."""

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
from .stage import allocate


@torch.inference_mode()
def check(mesh, args):
    torch.manual_seed(154)
    gold = torch.load(args.goldens / f"layer_{args.layer:02d}.pt", weights_only=True, mmap=True)
    rt = Runtime(mesh, sampler=False)
    rows = args.rows
    blocks = args.length // 32
    assert args.length % rows == 0 and args.length <= args.context
    layer = Mixer(mesh, Checkpoint(snapshot_path()), args.layer, Attention, readers=3)
    meta = rt.zeros(1, 32)
    width = 32 * ((args.context + 1023) // 1024)
    table = rt.zeros(1, width)
    ht = torch.zeros(1, width, dtype=torch.int32)
    ht[0, :blocks] = 1 + torch.randperm(blocks, dtype=torch.int32)
    rt.put(table, ht)
    exchange = Exchange(mesh, links=2).reserve(rows)
    activations = [allocate(mesh, 3 * rows, 3072) for _ in range(args.depth + 1)]
    rt.put(activations[0], torch.zeros(3 * rows, 3072, dtype=torch.bfloat16))
    compare = {}
    ops = []
    for i in range(args.depth):
        cache = []
        for name, n in (("kv", 512), ("index keys", 128)):
            buf = allocate(mesh, args.length + 32, n)
            rt.put(buf, torch.full((args.length + 32, n), 0.125, dtype=torch.bfloat16))
            compare[f"layer {i} {name}"] = buf
            cache.append(buf)
        pair = ProjectionPair(layer)
        op, _, update = pair.bind_wide(
            exchange, activations[i], activations[i + 1], rows, metadata=meta, cache=(*cache, 32), table=table
        )
        compare[f"layer {i} residual"] = activations[i + 1]
        compare["final update"] = update
        ops.append(op)

    def all_layers():
        for op in ops:
            op()

    all_layers()
    rt.sync()
    traces = []
    try:
        for op in [all_layers, *ops]:
            traces.append(rt.capture(op))
        rt.sync()

        def run(grouped, inputs):
            for start in range(0, args.length, rows):
                rt.put(activations[0], inputs[3 * start : 3 * (start + rows)])
                value = torch.zeros(1, 32, dtype=torch.int32)
                value[0, :3] = torch.tensor([start, 0, rows])
                rt.put(meta, value)
                if grouped:
                    rt.replay(traces[0])
                else:
                    rt.sync()
                    for trace in traces[1:]:
                        rt.replay(trace)
                        rt.sync()
            rt.sync()

        def collect():
            for name, buf in compare.items():
                for rank, t in enumerate(ttnn.get_device_tensors(buf)):
                    x = ttnn.to_torch(t).clone()
                    assert torch.isfinite(x).all(), (name, rank)
                    yield (name, rank), x

        for trial in range(args.repeats):
            order = torch.randint(len(gold["input"]), (args.length,))
            inputs = gold["input"][order].reshape(-1, 3072).bfloat16()
            run(True, inputs)
            expected = dict(collect())
            run(False, inputs)
            failed = []
            for key, x in collect():
                mask = expected[key] != x
                if mask.any():
                    failed.append(key)
                    print(
                        "different",
                        key,
                        int(mask.sum()),
                        "first",
                        int(mask.any(1).nonzero()[0]),
                        "max",
                        float((x - expected[key]).abs().max()),
                        flush=True,
                    )
            assert not failed, failed
            del expected
            print("exact schedule replay", trial, args.depth, args.rows, args.length, flush=True)
    finally:
        for trace in traces:
            rt.release(trace)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("goldens", type=Path)
    p.add_argument("--layer", type=int, default=5)
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--rows", type=int, choices=(128, 256, 512, 1024, 2048), default=2048)
    p.add_argument("--length", type=int, default=4096)
    p.add_argument("--context", type=int, default=33792)
    args = p.parse_args()
    torch.set_num_threads(4)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 4), trace_region_size=64000000, l1_small_size=24576)
    try:
        check(mesh, args)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
