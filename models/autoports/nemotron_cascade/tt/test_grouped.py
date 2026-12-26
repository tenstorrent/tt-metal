# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""TP partials and in-kernel clocks for packed expert waves."""

import argparse
import statistics
import time

import torch

import ttnn

from .layer import Weights, run, upload
from .model import host_tensor, load_layer


def test(mesh, weights, data, index, buffer):
    x, y = data["hidden"][index : index + 2]
    a = load_layer(mesh, weights, index, "E", 16)
    inp = upload(mesh, x)
    output = upload(mesh, torch.zeros((4, 128, 2688)), True)
    timing = ttnn.to_device(host_tensor(mesh, torch.zeros((100, 32), dtype=torch.int32)), mesh)

    routes = ttnn.to_device(host_tensor(mesh, torch.full((128, 16), -1, dtype=torch.int32)), mesh)

    def step(clock=None):
        run(
            mesh,
            32,
            x=inp,
            output=output,
            timing=clock,
            prompt_groups=True,
            batch_router=options.batched,
            route_pipeline=options.pipeline,
            local_moves=options.local,
            partial_layout=options.partial,
            line_exchange=options.lines,
            sparse_exchange=options.sparse,
            lookahead=options.lookahead,
            whole_experts=options.whole,
            schedule_workers=options.schedule_workers,
            buffer_wave=buffer,
            routes=routes if clock is not None else None,
            read_noc0=options.noc0,
            split=options.split,
            push_wave=options.push,
            pair_shared=options.pair,
            **a,
        )

    print("grouped", index, "launch", flush=True)
    step(timing)
    ts = torch.stack([ttnn.to_torch(t).long() for t in ttnn.get_device_tensors(timing)])
    print(
        "median cycles",
        [((ts[:, :84, k] - ts[:, :84, k - 1]) % 2**32).median().item() for k in range(1, 6)],
        flush=True,
    )
    print(
        "groups",
        ts[0, 0, 20].item(),
        "slices",
        ts[0, 0, 21].item(),
        "buffer",
        buffer,
        "stages",
        [((ts[:, :60, k] - ts[:, :60, k - 1]) % 2**32).median().item() for k in range(7, 12)],
    )
    result = sum(ttnn.to_torch(t).view(128, -1).float() for t in ttnn.get_device_tensors(output))
    gold = y - x
    errors = (result - gold).norm(dim=1) / gold.norm(dim=1)
    print(
        "branch median max",
        errors.median().item(),
        errors.max().item(),
        "global",
        float((result - gold).norm() / gold.norm()),
        flush=True,
    )
    gamma, state = weights.layer(index)
    actual_ids = ttnn.to_torch(ttnn.get_device_tensors(routes)[0]).view(128, 16)[:, :6].sort(dim=1).values

    def reference(rows, quantize):
        norm = torch.nn.functional.rms_norm(rows, (2688,), gamma.float(), 1e-5)
        if quantize:
            norm = norm.bfloat16().float()
        scores = (norm @ state["gate.weight"].float().T).sigmoid() + state["gate.e_score_correction_bias"].float()
        top = scores.topk(7)
        return top.indices[:, :6].sort(dim=1).values, top.values[:, 5] - top.values[:, 6]

    ids, gap = reference(x, False)
    rounded, _ = reference(x.bfloat16().float(), True)
    peak = int(errors.argmax())
    print(
        "routing",
        index,
        "different fp32",
        int((actual_ids != ids).any(1).sum()),
        "different rounded",
        int((actual_ids != rounded).any(1).sum()),
        "max row",
        peak,
        "margin",
        gap[peak].item(),
        "fp32",
        ids[peak].tolist(),
        "tt",
        actual_ids[peak].tolist(),
        flush=True,
    )
    assert (actual_ids >= 0).all()
    # Compare the packed wave against four independent fixed-order unions.
    out = upload(mesh, torch.zeros(4, 32, 2688), True)
    for j, block in enumerate(x.split(32)):
        source = upload(mesh, block)
        run(mesh, 32, x=source, output=out, route_union=True, **a)
        for actual, ref in zip(ttnn.get_device_tensors(output), ttnn.get_device_tensors(out)):
            tiled = ttnn.to_torch(actual).view(128, -1)[32 * j : 32 * j + 32]
            target = ttnn.to_torch(ref).view(32, -1)
            torch.testing.assert_close(tiled, target, atol=0, rtol=0)
    step()
    ttnn.synchronize_device(mesh)
    trace = ttnn.begin_trace_capture(mesh, cq_id=0)
    try:
        step()
    finally:
        ttnn.end_trace_capture(mesh, trace, cq_id=0)
    samples = []
    for _ in range(5):
        start = time.perf_counter()
        for i in range(20):
            ttnn.execute_trace(mesh, trace, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh)
        samples.append((time.perf_counter() - start) * 50)
    ttnn.release_trace(mesh, trace)
    print("grouped layer ms", statistics.median(samples), samples, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--schedule-workers", type=int, default=1)
    p.add_argument("--whole", action="store_true")
    p.add_argument("--lookahead", action="store_true")
    p.add_argument("--lines", type=int, choices=[0, 3, 4, 5, 6, 7, 8], default=0)
    p.add_argument("--partial", type=int, choices=[0, 1, 2], default=0)
    p.add_argument("--sparse", type=int, choices=[0, 1, 2, 3], default=0)
    p.add_argument("--local", type=int, default=0)
    p.add_argument("--batched", action="store_true")
    p.add_argument("--pipeline", action="store_true")
    p.add_argument("--layers", type=int, nargs="+", default=[1])
    p.add_argument("--noc0", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--compare-buffer", action="store_true")
    p.add_argument("--split", type=int, default=0, choices=[0, 1, 2, 3, 4, 5, 50, 60, 70])
    p.add_argument("--network-sweep", action="store_true")
    p.add_argument("--push", action="store_true")
    p.add_argument("--pair", action="store_true")
    p.add_argument("--buffer", action="store_true")
    options = p.parse_args()
    torch.set_num_threads(4)
    dev = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
        l1_small_size=24576,
        trace_region_size=16000000,
    )
    try:
        weights = Weights()
        data = torch.load("/tmp/cascade-reference/short.pt", mmap=True, weights_only=True)
        for index in options.layers:
            networks = [(options.lines, options.split)]
            if options.network_sweep:
                networks = [(4, 1), (4, 2), (4, 3), (6, 2), (6, 3), (8, 4), (8, 5)]
            for options.lines, options.split in networks:
                print("network", options.lines, options.split, flush=True)
                test(dev, weights, data, index, options.buffer)
                if options.compare_buffer:
                    test(dev, weights, data, index, True)
    finally:
        ttnn.close_mesh_device(dev)
