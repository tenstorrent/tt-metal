# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Compare cached shared weights and contiguous-row moves at all four shared wave counts."""

import argparse
import statistics
import time

import torch

import ttnn

from .layer import Weights, run, upload
from .model import host_tensor, load_layer


def test(mesh, carry=False, repeat=False, packets=False, runs=False, grouped=False, finish=False):
    hidden = torch.load("/tmp/cascade-reference/short.pt", weights_only=True, mmap=True)["hidden"]
    weights = Weights()
    out = upload(mesh, torch.zeros(4, 128, 2688), True)
    meta = ttnn.to_device(host_tensor(mesh, torch.zeros(1, 32, dtype=torch.int32)), mesh)
    timings = ttnn.to_device(host_tensor(mesh, torch.zeros(100, 32, dtype=torch.int32)), mesh)
    for i in (1, 8, 51):
        layer = load_layer(mesh, weights, i, "E", 16)
        values = hidden[i].float().reshape(128, 2688)
        if repeat:
            values = values[0:1].repeat(128, 1)
        x = upload(mesh, values, dtype=ttnn.float32)

        def step(mask, stamps=None):
            run(
                mesh,
                32,
                x=x,
                output=out,
                metadata=meta,
                prompt_groups=True,
                shared_tail=3 if carry or packets or grouped or finish else mask,
                ring_finish=mask if finish else 0,
                grouped_shared=mask if grouped else 0,
                relay_packet=mask + 3 if runs and mask else mask if packets else 0,
                carry_expert=mask if carry else 0,
                timing=stamps,
                **layer,
            )

        def read():
            return torch.stack([ttnn.to_torch(t).clone() for t in ttnn.get_device_tensors(out)])

        traces = []
        try:
            for n in (128, 97, 96, 65, 64, 33, 32, 1):
                host = torch.zeros(1, 32, dtype=torch.int32)
                host[0, 2] = n
                ttnn.copy_host_to_device_tensor(host_tensor(mesh, host), meta)
                for mask in range(4):
                    step(mask, timings)
                    actual = read()
                    if not mask:
                        assert torch.isfinite(actual).all() and actual.abs().sum() > 0
                        expected = actual
                    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                    stats = ttnn.to_torch(ttnn.get_device_tensors(timings)[0]).long()[0]
                    if carry:
                        if mask == 0:
                            target = stats[21] - 2 * ((n - 1) // 32)
                        for which, flag in ((23, 1), (24, 2)):
                            if mask & flag:
                                assert stats[22] + 2 <= stats[which] <= target
                            else:
                                assert stats[which] == target
                    else:
                        assert int(stats[21] - stats[23]) == (
                            2 * ((n - 1) // 32) if packets or grouped or finish or mask & 1 else 0
                        )
                    if n == 128:
                        step(mask)
                        ttnn.synchronize_device(mesh)
                        tr = ttnn.begin_trace_capture(mesh, cq_id=0)
                        try:
                            step(mask)
                        finally:
                            ttnn.end_trace_capture(mesh, tr, cq_id=0)
                        traces.append(tr)
                    samples = []
                    for _ in range(7 if n == 128 else 1):
                        start = time.perf_counter()
                        for t in range(6 if n == 128 else 1):
                            ttnn.execute_trace(mesh, traces[mask], cq_id=0, blocking=False)
                        ttnn.synchronize_device(mesh)
                        samples.append((time.perf_counter() - start) * 1000 / (t + 1))
                    torch.testing.assert_close(read(), expected, atol=0, rtol=0)
                    if n == 128:
                        print(
                            "shared tail",
                            i,
                            mask,
                            "slices",
                            int(stats[21]),
                            int(stats[23]),
                            int(stats[24]),
                            int(stats[22]),
                            "ms",
                            round(statistics.median(samples), 5),
                            flush=True,
                        )
                print("equal", i, n, flush=True)
        finally:
            for trace in traces:
                ttnn.release_trace(mesh, trace)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--carry", action="store_true")
    parser.add_argument("--repeat", action="store_true")
    parser.add_argument("--packets", action="store_true")
    parser.add_argument("--finish", action="store_true")
    parser.add_argument("--runs", action="store_true")
    parser.add_argument("--grouped", action="store_true")
    args = parser.parse_args()
    if args.finish and (args.grouped or args.carry or args.packets or args.runs):
        parser.error("Compare ring completion separately")
    if args.grouped and (args.carry or args.runs or args.packets):
        parser.error("Compare grouped shared waves separately")
    if args.runs:
        args.packets = True
    if args.carry and args.packets:
        parser.error("Test the two changes independently")
    torch.set_num_threads(4)
    dev = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
        l1_small_size=24576,
        trace_region_size=16000000,
    )
    try:
        test(dev, args.carry, args.repeat, args.packets, args.runs, args.grouped, args.finish)
    finally:
        ttnn.close_mesh_device(dev)
