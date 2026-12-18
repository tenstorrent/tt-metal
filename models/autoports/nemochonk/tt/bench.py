# SPDX-License-Identifier: Apache-2.0
"""Measure B1 trace replay at a fixed logical position and with device token feedback."""

import argparse
import statistics
import time
from pathlib import Path
from types import SimpleNamespace

import torch

import ttnn

from ..floors import BANDWIDTH, decode
from ..reference.fp32 import Checkpoint, snapshot_path
from ..serving.sampler.reference import VOCAB, pack
from .dsa.check import extend, projections
from .model import Model
from .runtime import Runtime


def seed_cache(model, cache, ckpt, folder, rt):
    torch.manual_seed(9123)
    for i, kind in enumerate(model.pattern):
        if kind != "*":
            continue
        kv, ik, _ = cache[i]
        gold = torch.load(folder / f"layer_{i:02d}.pt", weights_only=True, map_location="cpu", mmap=True)
        _, data, _, keys, _ = projections(gold["attention_input"], lambda k: ckpt(f"layers.{i}.attention." + k))
        for dst, src in [(kv, data), (ik, keys)]:
            rt.put(dst, extend(src, dst.shape[0])[: dst.shape[0]].bfloat16())
    rt.sync()
    print("seeded KV with short reference projections and noisy continuation")


def measure(rt, trace, trials, steps):
    wall = []
    for _ in range(trials):
        start = time.perf_counter_ns()
        for _ in range(steps):
            rt.replay(trace)
        rt.sync()
        wall.append((time.perf_counter_ns() - start) * 1e-6 / steps)
    return statistics.median(wall), [round(t, 4) for t in wall]


def run(mesh, args):
    size = max(args.contexts) + args.trials * args.steps + 16
    ckpt = Checkpoint(snapshot_path())
    model = Model(mesh, ckpt, 1, size, cache_dir=args.cache)
    for kind, layer in zip(model.pattern, model.layers):
        if kind == "M":
            layer.stage.compact = args.compact
    mem = ttnn.get_memory_view(mesh, ttnn.BufferType.DRAM)
    print(
        "free per bank after weights",
        mem.total_bytes_free_per_bank,
        "largest",
        mem.largest_contiguous_bytes_free_per_bank,
    )
    pages = (size + 31) // 32
    cache = model.allocate_kv_cache(pages + 1, 32)
    rt = Runtime(mesh)
    seed_cache(model, cache, ckpt, args.folder, rt)
    tokens = rt.zeros(1, 32, unsigned=True)
    pos = rt.zeros(1, 32)
    ids = rt.zeros(1, 32)
    table = rt.zeros(1, (pages + 31) // 32 * 32)
    host = torch.zeros(1, table.shape[-1], dtype=torch.int32)
    host[0, :pages] = torch.arange(1, pages + 1, dtype=torch.int32)
    rt.put(table, host)
    rt.set_policy(pack(SimpleNamespace(seed=[17], temperature=[0.8], top_p=[1.0], min_p=[0.005], top_k=[VOCAB])))
    step, logits = model.bind_decode(cache, tokens, pos, table, ids, 1)
    sample = rt.bind_sample(logits, tokens, pos, 1)

    def reset(p):
        loc = torch.full((1, 32), -1, dtype=torch.int32)
        loc[0, 0] = p
        rt.put(pos, loc)
        rt.put(tokens, torch.full((1, 32), 1043, dtype=torch.int32))
        rt.sync()

    reset(0)
    step()
    sample()
    rt.sync()
    traces = [rt.capture(step), rt.capture(lambda: (step(), sample()))]
    try:
        for context in args.contexts:
            # Every B1 route has ten distinct expert IDs, so the floor is independent of which ten.
            parts = decode(torch.arange(10).view(1, 1, 1, 10).expand(1, 28, 1, 10), context)
            floor = sum(parts.values()) * 1000 / BANDWIDTH
            for name, trace in zip(("forward", "feedback"), traces):
                reset(context)
                timing, series = measure(rt, trace, args.trials, args.steps)
                end = ttnn.to_torch(ttnn.get_device_tensors(pos)[0])[0, 0].item()
                print(
                    f"{name} B1 {context} floor={floor:.4f}ms step={timing:.4f}ms utilization={floor/timing:.3%} end={end} samples={series}"
                )
                assert end == context + (0 if name == "forward" else args.trials * args.steps)
                assert all(torch.isfinite(ttnn.to_torch(t)).all() for t in ttnn.get_device_tensors(logits))
    finally:
        for t in traces:
            rt.release(t)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--cache", type=Path)
    p.add_argument("--trials", type=int, default=5)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--compact", action="store_true")
    p.add_argument("--contexts", type=int, nargs="+", default=[4096, 32768])
    a = p.parse_args()
    torch.set_num_threads(6)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 4), trace_region_size=128000000, l1_small_size=24576)
    try:
        run(mesh, a)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
