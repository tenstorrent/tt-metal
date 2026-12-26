# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Compare receive, gate and schedule costs with TP enabled at every MoE layer."""

import json
import statistics
import time

import torch

import ttnn

from .collective import Collective, CollectivePool
from .layer import Weights, run, upload
from .model import host_tensor, load_layer


def test(mesh, batch=16):
    w = Weights()
    pattern = json.loads((w.path / "config.json").read_text())["hybrid_override_pattern"]
    ids = [i for i, c in enumerate(pattern) if c == "E"]
    assert len(ids) == 23
    data = torch.load("/tmp/cascade-reference/short.pt", mmap=True, weights_only=True)["hidden"]
    collective = Collective(mesh, batch, CollectivePool(mesh, prompt_pairs=True))
    layers = []
    for index in ids:
        layer = load_layer(mesh, w, index, "E", batch)
        layer["x"] = upload(mesh, torch.zeros(32, 2688), dtype=ttnn.float32)
        layer["output"] = upload(mesh, torch.zeros(32, 2688), dtype=ttnn.float32)
        layers.append(layer)
    clock = ttnn.to_device(host_tensor(mesh, torch.zeros(100, 32, dtype=torch.int32)), mesh)
    cases = [
        (1, False, 0, False),
        (4, False, 0, False),
        (4, True, 0, False),
        (4, True, 1, False),
        (4, True, 2, False),
        (4, True, 3, False),
        (4, True, 3, True),
    ]
    if batch == 1:
        cases = list(range(5))
    traces = []

    def step(cfg, profile=False):
        if batch == 16:
            split, ring, gate, active = cfg
            tuning = dict(split=split, decode_ring=ring, union_gate=gate, active_math=active)
        else:
            tuning = dict(pair_read=cfg)
        # One repeated first call closes the even pair of alternating
        # TP mailboxes. A second timing uses the same inputs on both sites.
        for j, layer in enumerate([*layers, layers[0]]):
            run(
                mesh,
                batch,
                route_union=batch == 16,
                collective=collective,
                site=j % 2,
                **tuning,
                timing=clock if profile and j == 23 else None,
                **layer,
            )

    def read():
        actual = []
        for layer in layers:
            ranks = [ttnn.to_torch(t).view(32, -1)[:batch].clone() for t in ttnn.get_device_tensors(layer["output"])]
            assert all(torch.equal(ranks[0], v) for v in ranks)
            actual.append(ranks[0])
        return torch.stack(actual)

    def set_inputs(valid):
        for i, layer in zip(ids, layers, strict=True):
            x = torch.zeros(32, 2688)
            x[:valid] = data[i, ::4][:valid]
            host = ttnn.from_torch(
                x, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)
            )
            ttnn.copy_host_to_device_tensor(host, layer["x"])

    try:
        set_inputs(batch)
        for cfg in cases:
            print("TP compile", cfg, flush=True)
            step(cfg, True)
            actual = read()
            if cfg == cases[0]:
                reference = actual
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)
            stamps = torch.stack([ttnn.to_torch(t).long() for t in ttnn.get_device_tensors(clock)])
            print(
                "writer cycles",
                cfg,
                [int(((stamps[:, :84, i] - stamps[:, :84, i - 1]) % 2**32).median()) for i in range(1, 7)],
                flush=True,
            )
        for cfg in cases:
            trace = ttnn.begin_trace_capture(mesh, cq_id=0)
            try:
                step(cfg)
            finally:
                ttnn.end_trace_capture(mesh, trace, cq_id=0)
            traces.append(trace)
        for valid in (16, 5, 0) if batch == 16 else (1, 0):
            set_inputs(valid)
            step(cases[0])
            ref = read()
            for trace, cfg in zip(traces, cases, strict=True):
                samples = []
                for _ in range(7):
                    start = time.perf_counter()
                    ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
                    samples.append((time.perf_counter() - start) * 1e3)
                current = read()
                torch.testing.assert_close(current, ref, rtol=0, atol=0)
                print(f"TP B{batch}", valid, cfg, "24 layers ms", round(statistics.median(samples), 4), flush=True)
    finally:
        for trace in traces:
            ttnn.release_trace(mesh, trace)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, choices=(1, 16), default=16)
    args = parser.parse_args()
    torch.set_num_threads(4)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    dev = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
        l1_small_size=24576,
        trace_region_size=192000000,
    )
    try:
        test(dev, args.batch)
    finally:
        ttnn.close_mesh_device(dev)
