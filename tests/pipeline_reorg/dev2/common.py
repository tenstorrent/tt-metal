# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
import json
import statistics
import time
from contextlib import contextmanager

import torch
import ttnn


def report(**data):
    print("RESULT", json.dumps(data), flush=True)


@contextmanager
def mesh(n):
    torch.set_num_threads(2)
    if n > 1:
        ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    device = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, n), trace_region_size=32000000)
    try:
        print("mesh", device.shape, device.compute_with_storage_grid_size())
        yield device
    finally:
        ttnn.close_mesh_device(device)


def put(device, x, dim=None, tiled=False):
    mapper = ttnn.ShardTensorToMesh(device, dim=dim) if dim is not None else ttnn.ReplicateTensorToMesh(device)
    return ttnn.from_torch(
        x,
        device=device,
        mesh_mapper=mapper,
        dtype=ttnn.bfloat16 if tiled else ttnn.uint32,
        layout=ttnn.TILE_LAYOUT if tiled else ttnn.ROW_MAJOR_LAYOUT,
    )


def read(t):
    return [ttnn.to_torch(x).int().long() for x in ttnn.get_device_tensors(t)]


@contextmanager
def capture(device, fn):
    for _ in range(2):
        fn()
    ttnn.synchronize_device(device)
    tid = ttnn.begin_trace_capture(device, cq_id=0)
    out = fn()
    ttnn.end_trace_capture(device, tid, cq_id=0)

    def replay():
        ttnn.execute_trace(device, tid, cq_id=0, blocking=False)

    try:
        replay()
        ttnn.synchronize_device(device)
        yield replay, out
    finally:
        ttnn.synchronize_device(device)
        ttnn.release_trace(device, tid)


def time_trace(device, replay, name, windows=7, repeats=20, **kwargs):
    replay()
    ttnn.synchronize_device(device)
    us = []
    for _ in range(windows):
        started = time.perf_counter_ns()
        for _ in range(repeats):
            replay()
        ttnn.synchronize_device(device)
        us.append(round((time.perf_counter_ns() - started) / repeats / 1000, 3))
    report(
        test=name,
        chips=device.get_num_devices(),
        median_us=statistics.median(us),
        windows=us,
        repeats=repeats,
        **kwargs,
    )


if __name__ == "__main__":
    with mesh(2) as device:
        for rows, cols in [(1, 32), (32, 256), (32, 512), (96, 256), (96, 768)]:
            x = torch.arange(2 * rows * cols, dtype=torch.int32).reshape(1, 1, 2 * rows, cols)
            t = put(device, x, 2)
            with capture(device, lambda: ttnn.all_gather(t, dim=2)) as (replay, out):
                assert all(torch.equal(y, x) for y in read(out))
                time_trace(device, replay, "all_gather", bytes_per_chip=rows * cols * 4)
        x = torch.randn(1, 1, 32, 152064).bfloat16()
        t = put(device, x, 3, True)
        for label, fn in [
            ("copy", lambda: ttnn.clone(t)),
            ("exp", lambda: ttnn.exp(t, fast_and_approximate_mode=False)),
            ("gather_logits", lambda: ttnn.all_gather(t, dim=3)),
        ]:
            with capture(device, fn) as (replay, out):
                time_trace(device, replay, label, bytes_per_chip=x.numel())
