# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Verify a hierarchical top-six against the original scalar router."""

import statistics
import time

import torch

import ttnn

from .layer import Weights, run, upload
from .model import host_tensor, load_layer
from .moe import bias_rows


def test(mesh, data, index, weights):
    layer = load_layer(mesh, weights, index, "E", 16)
    inp = upload(mesh, torch.zeros(32, 2688), dtype=ttnn.float32)
    out = upload(mesh, torch.zeros(4, 32, 2688), True)
    routes = ttnn.to_device(host_tensor(mesh, torch.full((16, 16), -1, dtype=torch.int32)), mesh)
    timing = ttnn.to_device(host_tensor(mesh, torch.zeros(100, 32, dtype=torch.int32)), mesh)

    def step(split, log, packed=False, publish=0):
        run(
            mesh,
            1,
            x=inp,
            output=out,
            split_gate=split,
            packed_rank=packed,
            gate_publish=publish,
            routes=routes if log else None,
            timing=timing if log else None,
            **layer,
        )

    def read():
        ids = ttnn.to_torch(ttnn.get_device_tensors(routes)[0]).view(16, 16)[0].clone()
        y = torch.stack([ttnn.to_torch(d).view(32, -1)[0].clone() for d in ttnn.get_device_tensors(out)])
        return ids, y

    for i in range(0, 128, 4):
        x = torch.zeros(32, 2688)
        x[0] = data[index, i]
        value = ttnn.from_torch(
            x, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)
        )
        ttnn.copy_host_to_device_tensor(value, inp)
        step(False, True)
        gold = read()
        step(True, True)
        torch.testing.assert_close(read(), gold, rtol=0, atol=0)
        for split in (False, True):
            step(split, True, True)
            torch.testing.assert_close(read(), gold, rtol=0, atol=0)
        for publish in (1, 2, 3):
            step(True, True, True, publish)
            torch.testing.assert_close(read(), gold, rtol=0, atol=0)
    configs = [(False, False, 0), (True, False, 0), (False, True, 0)] + [(True, True, i) for i in range(4)]
    for split, packed, publish in configs:
        step(split, True, packed, publish)
        ts = torch.stack([ttnn.to_torch(d).long() for d in ttnn.get_device_tensors(timing)])
        d = ((ts[:, :84, 4] - ts[:, :84, 2]) % 2**32).median()
        step(split, False, packed, publish)
        ttnn.synchronize_device(mesh)
        trace = ttnn.begin_trace_capture(mesh, cq_id=0)
        try:
            for _ in range(4):
                step(split, False, packed, publish)
        finally:
            ttnn.end_trace_capture(mesh, trace, cq_id=0)
        samples = []
        for _ in range(7):
            t = time.perf_counter()
            for _ in range(15):
                ttnn.execute_trace(mesh, trace, cq_id=0, blocking=False)
            ttnn.synchronize_device(mesh)
            samples.append((time.perf_counter() - t) * 1e6 / 60)
        ttnn.release_trace(mesh, trace)
        torch.testing.assert_close(read()[1], gold[1], rtol=0, atol=0)
        print(
            "router",
            index,
            split,
            packed,
            publish,
            "cycles",
            int(d),
            "us",
            round(statistics.median(samples), 3),
            flush=True,
        )
    # All sigmoid scores and corrections tied, including across shards.
    layer["up"] = upload(mesh, torch.zeros(2688, 128))
    layer["aux"][2] = upload(mesh, torch.zeros(32, 128), dtype=ttnn.float32)
    step(False, True)
    tied = read()
    assert tied[0][:6].tolist() == list(range(6))
    step(True, True)
    torch.testing.assert_close(read(), tied, rtol=0, atol=0)
    layer["aux"][2] = upload(mesh, bias_rows(torch.zeros(128)), dtype=ttnn.float32)
    for split in (False, True):
        step(split, True, True)
        torch.testing.assert_close(read(), tied, rtol=0, atol=0)
    for publish in (1, 2, 3):
        step(True, True, True, publish)
        torch.testing.assert_close(read(), tied, rtol=0, atol=0)


if __name__ == "__main__":
    torch.set_num_threads(4)
    dev = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
        l1_small_size=24576,
        trace_region_size=16000000,
    )
    try:
        data = torch.load("/tmp/cascade-reference/short.pt", weights_only=True, mmap=True)
        weights = Weights()
        for idx in (1, 22, 51):
            test(dev, data["hidden"], idx, weights)
    finally:
        ttnn.close_mesh_device(dev)
