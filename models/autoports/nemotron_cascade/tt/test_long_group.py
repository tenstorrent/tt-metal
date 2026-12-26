# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Validate token assignment/scatter and FMA order on multi-page expert waves."""

import argparse
import statistics
import time

import torch

import ttnn

from .layer import Weights, run, upload
from .model import host_tensor, load_layer


def exercise(mesh, weights, data, index, fp32, repeated):
    dtype = ttnn.float32 if fp32 else ttnn.bfloat16
    a = load_layer(mesh, weights, index, "E", 16)
    x = data["hidden"][index]
    if repeated:
        x = x[0].expand(args.length, -1)
    else:
        # Preserve an unmodified golden block, and vary the others to
        # cover token tails and tiny expert loads.
        x = torch.cat(
            [x] + [x[torch.randperm(128)] + x.std() * torch.randn_like(x) * 0.12 for _ in range(args.length // 128 - 1)]
        )
    inp = upload(mesh, x, dtype=dtype)
    out = upload(mesh, torch.zeros((4, args.length, 2688)), True)
    timing = ttnn.to_device(host_tensor(mesh, torch.zeros((100, 32), dtype=torch.int32)), mesh)

    def step(clock=None):
        run(
            mesh,
            32,
            x=inp,
            output=out,
            prompt_groups=True,
            batch_router=args.batched,
            route_pipeline=args.pipeline,
            local_moves=args.local,
            parallel_bucket=args.parallel,
            retain_down=args.retain,
            down_depth=args.down_depth,
            dense_tiles=args.dense,
            share_up=args.share_up,
            row_multicast=args.row_multicast,
            row_offsets=args.row_offsets,
            local_relay=args.local_relay,
            early_scatter=args.early_scatter,
            peer_retire=args.peer_retire,
            launch_tiles=args.launch_tiles,
            overlap_prefix=args.overlap_prefix,
            packed_rank=args.packed_rank,
            pipe_gather=args.gather,
            reader_gather=args.reader_gather,
            relay_packet=args.packets,
            ring_finish=args.finish,
            overlap_gate=args.overlap_gate,
            partial_layout=args.partial,
            line_exchange=args.lines,
            split=args.split,
            timing=clock,
            **a,
        )

    print("test long expert", index, dtype, repeated, flush=True)
    step(timing)
    ts = torch.stack([ttnn.to_torch(t).long() for t in ttnn.get_device_tensors(timing)])
    print("all waves", [ts[:, :84, k].median().item() for k in range(25, 30)], flush=True)
    for stages in [[0, 1, 2, 3, 4, 5], [2, 7, 8, 9, 10, 3]]:
        cycles = [((ts[:, :84, k] - ts[:, :84, j]) % 2**32).median().item() for j, k in zip(stages, stages[1:])]
        print("tiles", ts[0, 0, 20].item(), "stages", stages, "cycles", cycles, flush=True)
    actual = [ttnn.to_torch(t).view(args.length, -1).clone() for t in ttnn.get_device_tensors(out)]
    assert all(v.isfinite().all() for v in actual)
    ref = upload(mesh, torch.zeros((4, 128, 2688)), True)
    for b, rows in enumerate(x.split(128)):
        run(mesh, 32, x=upload(mesh, rows, dtype=dtype), output=ref, prompt_groups=True, **a)
        for rank, v in enumerate(ttnn.get_device_tensors(ref)):
            target = ttnn.to_torch(v).view(128, -1)
            torch.testing.assert_close(actual[rank][b * 128 : b * 128 + 128], target, atol=0, rtol=0)
    print("equals", args.length // 128, "T128 calls", flush=True)
    step()
    ttnn.synchronize_device(mesh)
    trace = ttnn.begin_trace_capture(mesh, cq_id=0)
    try:
        step()
    finally:
        ttnn.end_trace_capture(mesh, trace, cq_id=0)
    samples = []
    for i in range(5):
        start = time.perf_counter()
        for _ in range(4):
            ttnn.execute_trace(mesh, trace, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh)
        samples.append((time.perf_counter() - start) * 250)
    ttnn.release_trace(mesh, trace)
    print("long expert ms", statistics.median(samples), samples, flush=True)
    for rank, t in enumerate(ttnn.get_device_tensors(out)):
        torch.testing.assert_close(ttnn.to_torch(t).view(args.length, -1), actual[rank], atol=0, rtol=0)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--length", type=int, choices=(256, 512, 1024), default=1024)
    p.add_argument("--lines", type=int, choices=[0, 3, 4, 5, 6, 7, 8], default=0)
    p.add_argument("--partial", type=int, choices=[0, 1, 2], default=0)
    p.add_argument("--split", type=int, default=0)
    p.add_argument("--local", type=int, default=0)
    p.add_argument("--overlap-gate", type=int, default=0)
    p.add_argument("--share-up", type=int, default=0)
    p.add_argument("--peer-retire", action="store_true")
    p.add_argument("--launch-tiles", type=int, default=0, choices=[-32, -16, 0, 16, 32])
    p.add_argument("--packed-rank", action="store_true")
    p.add_argument("--overlap-prefix", type=int, choices=range(4), default=0)
    p.add_argument("--early-scatter", type=int, choices=(0, 1, 2), default=0)
    p.add_argument("--local-relay", type=int, default=0)
    p.add_argument("--row-offsets", type=int, default=0)
    p.add_argument("--row-multicast", type=int, default=0)
    p.add_argument("--finish", type=int, default=0)
    p.add_argument("--packets", type=int, default=0)
    p.add_argument("--reader-gather", type=int, default=0)
    p.add_argument("--gather", type=int, default=0)
    p.add_argument("--dense", type=int, default=0)
    p.add_argument("--retain", type=int, default=0)
    p.add_argument("--down-depth", type=int, default=30)
    p.add_argument("--parallel", action="store_true")
    p.add_argument("--batched", action="store_true")
    p.add_argument("--pipeline", action="store_true")
    p.add_argument("--layers", type=int, nargs="+", default=[1])
    p.add_argument("--fp32", action="store_true")
    p.add_argument("--stress", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(1729)
    dev = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
        l1_small_size=24576,
        trace_region_size=16000000,
    )
    try:
        data = torch.load("/tmp/cascade-reference/short.pt", weights_only=True, mmap=True)
        weights = Weights()
        for index in args.layers:
            exercise(dev, weights, data, index, args.fp32, False)
            if args.stress:
                exercise(dev, weights, data, index, args.fp32, True)
    finally:
        ttnn.close_mesh_device(dev)
