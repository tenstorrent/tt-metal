# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Paired TP attention calls with identical history and different projection placement."""

import argparse
import statistics
import time

import torch

import ttnn

from .collective import Collective
from .layer import Weights, run, upload
from .model import host_tensor, load_layer


def trial(mesh, sweep=False):
    model = load_layer(mesh, Weights(), 5, "*", 1)
    hidden = torch.load("/tmp/cascade-reference/short.pt", mmap=True, weights_only=True)["hidden"][5]
    x = upload(mesh, hidden[:32].reshape(32, 2688).float(), dtype=ttnn.float32)
    out = upload(mesh, torch.zeros(32, 2688), dtype=ttnn.float32)
    table = torch.randperm(8192 if sweep else 1025, dtype=torch.int32)
    pages = torch.zeros(1, 8192, dtype=torch.int32)
    pages[0, : len(table)] = table
    info = torch.full((1, 32), -1, dtype=torch.int32)
    info[0, :2] = 0
    meta = ttnn.to_device(host_tensor(mesh, info), mesh)
    stamps = ttnn.to_device(host_tensor(mesh, torch.zeros(100, 32, dtype=torch.int32)), mesh)
    cache = [upload(mesh, torch.randn(len(table), 128, 128, dtype=torch.bfloat16)) for _ in range(2)]
    kw = dict(
        model,
        x=x,
        output=out,
        aux=cache,
        pages=ttnn.to_device(host_tensor(mesh, pages), mesh),
        metadata=meta,
        collective=Collective(mesh, 1),
    )

    def run_pair(placement, clock=None):
        split, late = placement
        for site in (0, 1):
            run(mesh, 1, split=split, qkv_tiles=late, timing=clock, site=site, **kw)

    settings = [(s, k) for s in (0, 1, 60) for k in (0, 12, 24, 36)]
    positions = [127, 4096, 32767, 32768, 65536, 131072]
    if sweep:
        positions.append(1048575)
        settings = [(0, 0), *((s, 24) for s in (40, 44, 48, 50, 54, 56, 60, 64, 70, 80)), (60, 0), (60, 12)]
    traces = {}
    references = {}
    try:
        for setting in settings:
            run_pair(setting)
            run_pair(setting, stamps)
            ttnn.synchronize_device(mesh)
            trace = ttnn.begin_trace_capture(mesh, cq_id=0)
            try:
                run_pair(setting)
            finally:
                ttnn.end_trace_capture(mesh, trace, cq_id=0)
            traces[setting] = trace
            print("captured", setting, flush=True)
        for pos in positions:
            info[0, 1] = pos
            ttnn.copy_host_to_device_tensor(host_tensor(mesh, info), meta)
            # Re-establish the identical baseline after writing the previous
            # context's final row. This row is never read by the same step.
            for setting in [*settings, settings[0]]:
                trace = traces[setting]
                ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
                samples = []
                for _ in range(7):
                    start = time.perf_counter()
                    for _ in range(24):
                        ttnn.execute_trace(mesh, trace, cq_id=0, blocking=False)
                    ttnn.synchronize_device(mesh)
                    samples.append(1e6 * (time.perf_counter() - start) / 48)

                def read():
                    rows = [ttnn.to_torch(t).view(32, 2688)[0].float().clone() for t in ttnn.get_device_tensors(out)]
                    assert torch.isfinite(rows[0]).all() and rows[0].abs().sum() > 0
                    for row in rows[1:]:
                        torch.testing.assert_close(row, rows[0], atol=0, rtol=0)
                    return rows[0]

                actual = read()
                if setting == settings[0] and pos not in references:
                    references[pos] = actual
                torch.testing.assert_close(actual, references[pos], atol=0, rtol=0)
                run_pair(setting, stamps)
                torch.testing.assert_close(read(), references[pos], atol=0, rtol=0)
                ticks = torch.stack([ttnn.to_torch(t).long()[:84] for t in ttnn.get_device_tensors(stamps)])
                spans = [int(((ticks[..., k] - ticks[..., 0]) % 2**32).median()) for k in (2, 3, 4, 9)]
                print("exact", pos, *setting, round(statistics.median(samples), 3), spans, flush=True)
    finally:
        for trace in traces.values():
            ttnn.release_trace(mesh, trace)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sweep", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(47711)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    device = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        l1_small_size=24576,
        trace_region_size=32000000,
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
    )
    try:
        trial(device, args.sweep)
    finally:
        ttnn.close_mesh_device(device)
