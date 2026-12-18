# SPDX-License-Identifier: Apache-2.0
"""Replay a traced model with forced token inputs, including the full TP vocabulary."""

import argparse
import json
import time
from pathlib import Path

import torch

import ttnn

from ..reference.fp32 import Checkpoint, snapshot_path
from ..reference.score import score
from .dense import ring
from .model import Model
from .runtime import Runtime


def teacher(mesh, model, cache, folder, limit, context, compact=False, batch=1):
    def load(name):
        return torch.load(folder / f"{name}.pt", map_location="cpu", weights_only=True, mmap=True)

    for k, layer in zip(model.pattern, model.layers):
        if k == "M":
            layer.stage.compact = compact
    rt = Runtime(mesh, sampler=False)
    data = load("tokens")
    tokens = data["input_ids"][:limit]
    ref = load("logits")
    ptr = rt.zeros(1, 32, unsigned=True)
    pos = rt.zeros(1, 32)
    ids = rt.zeros(1, 32)
    table = rt.zeros(batch, ((context + 1023) // 1024) * 32)
    rt.put(table, torch.arange(1, batch * table.shape[1] + 1, dtype=torch.int32).view(batch, -1))
    lanes = torch.zeros(1, 32, dtype=torch.int32)
    lanes[0, :batch] = torch.arange(batch).flip(0)
    rt.put(ids, lanes)
    offsets = (torch.arange(batch) * 19) % len(tokens)
    offsets[-1] = 0
    host = torch.zeros(1, 32, dtype=torch.int32)
    positions = torch.full_like(host, -1)

    def select(i):
        host[0, :batch] = tokens[(i + offsets) % len(tokens)]
        positions[0, :batch] = i
        rt.put(pos, positions)
        rt.put(ptr, host)

    select(0)
    step, logits = model.bind_decode(cache, ptr, pos, table, ids, batch)
    print("free L1", ttnn.get_memory_view(mesh, ttnn.BufferType.L1).total_bytes_free_per_bank, flush=True)
    print("warmup", batch, len(model.layers), compact, flush=True)
    step()
    rt.sync()
    print("capture", flush=True)
    trace = rt.capture(step)
    full = len(model.layers) == 72
    last = load("layer_70" if full else "layer_05")["output"]
    count = len(tokens)
    measured = torch.empty(count, 262144)
    try:
        start = time.monotonic()
        for i in range(count):
            select(i)
            rt.replay(trace)
            handle, _ = rt.read(logits, tokens=False, asynchronous=False)
            rows = rt.to_host(handle, tokens=False, count=batch)[:, 0]
            assert torch.isfinite(rows).all()
            assert torch.equal(rows[0], rows[-1]), "identical rows in separate KV pages and state lanes diverged"
            measured[i] = rows[0]
            if i in (0, 1, 2, 17) or (i + 1) % 64 == 0 or i == count - 1:
                residual = (
                    model.residuals[len(model.layers) % 3]
                    if batch == 1
                    else model.boundary.residuals[len(model.layers) % 3]
                )
                actual = (
                    ring.tile_rows_to_flat(
                        ttnn.to_torch(ttnn.get_device_tensors(residual)[0]), 9216 * model.bucket if batch > 1 else 9216
                    )
                    .float()
                    .flatten()[:9216]
                )
                expected = last[i].flatten()
                relative = (actual - expected).norm() / expected.norm()
                print(f"step {i}, residual relative L2={relative:.6f}, {time.monotonic()-start:.3f}s", flush=True)
                assert torch.isfinite(relative)
                if full:
                    print("top1", measured[i].argmax().item(), "fp32", ref["logits"][i].argmax().item())
        rt.sync()
        start = time.monotonic()
        for _ in range(64):
            rt.replay(trace)
        rt.sync()
        print(f"fixed-position replay {(time.monotonic()-start)*1000/64:.4f} ms")
    finally:
        rt.release(trace)
    if full:
        reference = {key: ref[key][:count] for key in ("positions", "logits")}
        candidate = dict(positions=torch.arange(count), logits=measured)
        print(json.dumps(score(reference, candidate, data["score_mask"])))
        torch.save(candidate, f"candidate_{'compact' if compact else 'baseline'}.pt")
    else:
        assert relative < 0.04


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--cache", type=Path)
    p.add_argument("--prefix-layers", action="store_true", help="Check first seven fused sublayers against layer_05")
    p.add_argument("--limit", type=int, default=512)
    p.add_argument("--context", type=int, default=32768)
    p.add_argument("--compact", action="store_true")
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--both", action="store_true")
    a = p.parse_args()
    assert a.limit <= a.context
    torch.set_num_threads(6)
    ckpt = Checkpoint(snapshot_path())
    if a.prefix_layers:
        ckpt.config["hybrid_layer_pattern"] = ckpt.config["hybrid_layer_pattern"][:7]
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 4), trace_region_size=128000000, l1_small_size=24576)
    try:
        model = Model(mesh, ckpt, a.batch, a.context, cache_dir=a.cache)
        cache = model.allocate_kv_cache(a.batch * ((a.context + 1023) // 1024) * 32 + 1, 32)
        for compact in [False, True] if a.both else [a.compact]:
            teacher(mesh, model, cache, a.folder, a.limit, a.context, compact, a.batch)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
