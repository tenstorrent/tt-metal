# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Compare expert projection accuracy and cross-batch identity on fixed inputs."""

import argparse
import json
import os
import statistics
import time
from pathlib import Path

import torch

import ttnn

from ..reference.goldens import Checkpoint
from .collective import Collective, CollectivePool
from .layer import Weights, run, upload
from .model import host_tensor, load_layer
from .moe import gate_planes
from .sampler import Sampler


def bench(mesh, step, repeats):
    step()
    ttnn.synchronize_device(mesh)
    trace = ttnn.begin_trace_capture(mesh, cq_id=0)
    try:
        step()
    finally:
        ttnn.end_trace_capture(mesh, trace, cq_id=0)
    try:
        times = []
        for _ in range(5):
            start = time.perf_counter()
            for _ in range(repeats):
                ttnn.execute_trace(mesh, trace, cq_id=0, blocking=False)
            ttnn.synchronize_device(mesh)
            times.append((time.perf_counter() - start) * 1e6 / repeats)
    finally:
        ttnn.release_trace(mesh, trace)
    return statistics.median(times)


@torch.inference_mode()
def check(mesh, pool, weights, cpu, folder, index, widths, relays, heights, pipelines):
    x = torch.load(folder / f"residual-{index-1}.pt", mmap=True, weights_only=True)[-1024:]
    layer = load_layer(mesh, weights, index, "E", 16)
    block = cpu.block(index)
    ordinary = layer["up"]
    assert ordinary.shape[-2] == 2688
    paired = (
        upload(mesh, gate_planes(block.mixer.gate.weight)) if os.getenv("CASCADE_GATE_SPLIT", "0") == "1" else ordinary
    )
    gold = block(x[None])[0]
    gate = block.mixer.gate(block.norm(x))[2].reshape(-1, 6).sort(1).values
    gate_scores = (block.norm(x) @ block.mixer.gate.weight.T).sigmoid().gather(1, gate)
    coeff = gate_scores * 2.5 / gate_scores.sum(1, keepdim=True)
    del block
    assert torch.isfinite(gold).all()
    original = {}
    for n in widths:
        rows = max(n, 32)
        grouped = n >= 128
        union = 1 < n <= 32
        b = min(n, 32)
        ring = Collective(mesh, b, pool)
        inp = upload(mesh, x[:rows], dtype=ttnn.float32)
        out = upload(mesh, torch.zeros(rows, 2688), dtype=ttnn.float32)
        routes = ttnn.to_device(host_tensor(mesh, torch.full((rows, 16), -1, dtype=torch.int32)), mesh)

        def read():
            shards = [ttnn.to_torch(t).view(rows, -1)[:n].clone() for t in ttnn.get_device_tensors(out)]
            for a in shards[1:]:
                torch.testing.assert_close(a, shards[0], atol=0, rtol=0)
            return shards[0]

        options = [(False, 0), (True, 0)]
        if grouped:
            options.extend((True, k) for k in relays)
        paths = [(precise, relay, 32) for precise, relay in options]
        if n <= 16:
            paths.extend((True, 0, h) for h in heights if h == 16 or n == 1)
        programs = [(precise, relay, h, 0) for precise, relay, h in paths]
        if n <= 16:
            programs.extend((True, 0, h, k) for h in (heights or [32]) if n == 1 or h == 16 for k in pipelines)
        for precise, relay, height, pipeline in programs:
            pipe = {1: "CASCADE_GATE_PIPE", 16: "CASCADE_UNION_FULL"}.get(n, "CASCADE_UNION_PIPE")
            os.environ[pipe] = str(pipeline)
            os.environ["CASCADE_EXPERT_ROWS"] = str(height)
            os.environ["CASCADE_EXPERT_RELAY"] = str(relay)
            layer["wide_expert"] = precise
            layer["up"] = paired if precise else ordinary

            def step(log=False):
                run(
                    mesh,
                    b,
                    x=inp,
                    output=out,
                    collective=None if grouped else ring,
                    prompt_tp=ring if grouped else None,
                    routes=routes if log else None,
                    route_union=union,
                    prompt_groups=grouped,
                    packed_rank=True,
                    share_up=3 if n > 128 else 0,
                    row_offsets=3 if n > 128 else 0,
                    local_relay=2 if n > 128 else 0,
                    early_scatter=int(n > 128),
                    reader_gather=3 if n > 128 else 0,
                    shared_tail=3 if n == 128 else 0,
                    local_moves=1 if n == 128 else None,
                    page_pack=3 if n == 128 else 0,
                    ring_finish=3 if grouped else 0,
                    overlap_prefix=int(n > 128),
                    relay_packet=2 if grouped else 0,
                    **layer,
                )

            print("Checking", index, n, precise, relay, flush=True)
            step(True)
            actual = read()
            chosen = [ttnn.to_torch(t).view(rows, 16)[:n, :6].sort(1).values for t in ttnn.get_device_tensors(routes)]
            assert (chosen[0] >= 0).all() and (chosen[0] < 128).all()
            for other in chosen[1:]:
                torch.testing.assert_close(other, chosen[0], atol=0, rtol=0)
            same = (chosen[0] == gate[:n]).all(1)
            error = (actual - gold[:n]).norm(dim=1)
            denom = (gold[:n] - x[:n]).norm(dim=1)
            assert torch.isfinite(error).all() and (denom > 0).all()
            if precise:
                large = torch.where(same & (error > 0.001 * denom))[0]
                if len(large):
                    codes = ttnn.to_torch(ttnn.get_device_tensors(routes)[0]).view(rows, 16)[large[:8]]
                    print("Logged expert IDs and weight codes", codes.tolist(), flush=True)
                    print(
                        "Unexpected matched-row error",
                        index,
                        n,
                        len(large),
                        [
                            (i, float(error[i] / denom[i]), gate[i].tolist(), coeff[i].tolist())
                            for i in large[:8].tolist()
                        ],
                        flush=True,
                    )
            us = bench(mesh, step, 24 if n == 1 else 4)
            print(
                json.dumps(
                    dict(
                        layer=index,
                        n=n,
                        precise=precise,
                        relay=relay,
                        height=height,
                        pipeline=pipeline,
                        us=us,
                        errors=int((~same).sum()),
                        rel=float(error.norm() / denom.norm()),
                        matched=float(error[same].norm() / denom[same].norm()) if same.any() else None,
                        maximum=float((error / denom).max()),
                    )
                ),
                flush=True,
            )
            torch.testing.assert_close(read(), actual, atol=0, rtol=0)
            if precise not in original:
                original[precise] = actual, chosen[0]
            ref, ids = original[precise]
            torch.testing.assert_close(chosen[0], ids[:n], atol=0, rtol=0)
            torch.testing.assert_close(actual, ref[:n], atol=0, rtol=0)
    print("Exact across all widths", index, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--layers", type=int, nargs="+", default=[1, 3, 22])
    p.add_argument("--widths", type=int, nargs="+", default=[1024, 128, 32, 16, 1])
    p.add_argument("--relays", type=int, nargs="+", default=[])
    p.add_argument("--heights", type=int, choices=[8, 16], nargs="+", default=[])
    p.add_argument("--pipelines", type=int, nargs="+", default=[])
    args = p.parse_args()
    torch.set_num_threads(3)
    os.environ["CASCADE_EXPERT_PRECISION"] = "bf16"
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    dev = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        l1_small_size=24576,
        trace_region_size=48000000,
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
    )
    try:
        w = Weights()
        checkpoint = Checkpoint(w.path)
        shared = CollectivePool(dev, prompt_pairs=True)
        sampler = Sampler(dev)
        for i in args.layers:
            check(
                dev,
                shared,
                w,
                checkpoint,
                args.folder,
                i,
                sorted(set(args.widths), reverse=True),
                args.relays,
                args.heights,
                args.pipelines,
            )
    finally:
        ttnn.close_mesh_device(dev)
