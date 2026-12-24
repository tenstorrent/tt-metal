# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Benchmark cached, interleaved FP32 last-axis variance and standard deviation."""

import argparse
import json
from pathlib import Path
import statistics
import time

import torch
import ttnn


SHAPES = [(32, 1024), (32, 2048), (32, 4096), (32, 8192), (32, 8193), (32, 16384), (128, 8192), (4096, 4096)]


def measure(device, operation):
    trace = ttnn.begin_trace_capture(device, cq_id=0)
    _output = operation()  # Keep the captured output allocated through the last replay.
    ttnn.end_trace_capture(device, trace, cq_id=0)
    try:
        samples = []
        for iteration in range(6):
            start = time.perf_counter_ns()
            for _ in range(100):
                ttnn.execute_trace(device, trace, cq_id=0, blocking=False)
            ttnn.synchronize_device(device)
            if iteration:
                samples.append((time.perf_counter_ns() - start) / 100_000)
        return samples
    finally:
        ttnn.release_trace(device, trace)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="JSON file for per-round latencies in microseconds")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--shapes", nargs="+", help="Override the sweep, e.g. 32x8192 640x4096")
    parser.add_argument("--existing-path", action="store_true", help="Use the existing row partition on the full grid")
    args = parser.parse_args()
    shapes = [tuple(map(int, shape.lower().split("x"))) for shape in args.shapes] if args.shapes else SHAPES
    torch.manual_seed(69121)
    env = ttnn.MetalEnv()
    device = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), physical_device_ids=[args.device], env=env, l1_small_size=0)
    try:
        kwargs = {}
        if args.existing_path:
            grid = device.compute_with_storage_grid_size()
            kwargs["sub_core_grids"] = ttnn.CoreRangeSet(
                {ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))}
            )
        results = {}
        for height, width in shapes:
            values = torch.randn(1, 1, height, width)
            tensor = ttnn.from_torch(values, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
            for name in ("var", "std"):
                op = getattr(ttnn, name)

                def run():
                    return op(tensor, dim=-1, keepdim=True, correction=False, **kwargs)

                actual = ttnn.to_torch(run())
                reference = getattr(torch, name)(values.double(), dim=-1, keepdim=True, correction=0)
                torch.testing.assert_close(actual, reference.float(), atol=1e-5, rtol=1e-4)
                key = f"{name}_{height}x{width}"
                results[key] = measure(device, run)
                print(f"{key}: {statistics.median(results[key]):.2f} us", flush=True)
        args.output.write_text(json.dumps(results, indent=2) + "\n")
    finally:
        ttnn.close_mesh_device(device)


if __name__ == "__main__":
    main()
