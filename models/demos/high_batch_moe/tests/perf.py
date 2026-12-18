# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""Uniform top-12 routing on one Galaxy. Invoke explicitly with pytest -s tests/perf.py."""
import os
import statistics
import threading
import time
from pathlib import Path

import pytest
import torch
import ttnn

from ..config import LayerConfig
from ..layer import MoE, device_params
from . import test_layer as data

LENGTHS = (
    5120,
    23296,
    38912,
    76800,
    111616,
    153600,
    204800,
    302368,
    416000,
    480000,
    588384,
    640000,
    720000,
    874368,
    1000000,
)
METHODS = ("EP32", "EP8WS4", "EP4WS8", "WS", "WS-striped")
BLOCKS, REPLAYS = 3, 5


def sample_clocks(stop, samples):
    paths = list(Path("/sys/class/tenstorrent").glob("*/tt_aiclk"))
    while paths and not stop.is_set():
        try:
            values = [int(path.read_text()) for path in paths]
        except (OSError, ValueError):
            return
        samples.append((time.perf_counter_ns(), values))
        stop.wait(0.01)


def measure(plan, x):
    plan.capture(x)
    for _ in range(2):
        plan.replay()
    ttnn.synchronize_device(plan.mesh)
    plan.check_capacity()

    times, samples = [], []
    stop = threading.Event()
    monitor = threading.Thread(target=sample_clocks, args=(stop, samples))
    monitor.start()
    try:
        start = time.perf_counter_ns()
        for _ in range(BLOCKS):
            before = time.perf_counter_ns()
            for _ in range(REPLAYS):
                plan.replay()
            ttnn.synchronize_device(plan.mesh)
            end = time.perf_counter_ns()
            times.append((end - before) / 1e6 / REPLAYS)
    finally:
        stop.set()
        monitor.join()

    plan.check_capacity()
    row = ttnn.to_torch(ttnn.get_device_tensors(plan.y)[0])[0].float()
    assert torch.isfinite(row).all() and row.abs().max() > 0
    clocks = [mhz for ts, values in samples if start <= ts <= end for mhz in values]
    return statistics.median(times), statistics.median(clocks) if clocks else None


def benchmark(mesh, x, n, bits, method, weights):
    # EP32 has fixed list storage. EP8WS4 uses a 17-bit index into eight padded shards.
    if (method == "EP32" and n > 3488) or (method == "EP8WS4" and n >= 16384):
        return None
    plan = MoE(mesh, n, method.removesuffix("-striped"), bits, striped=method == "WS-striped")
    try:
        # All methods use the same physical slice layout for a given precision.
        # The repeated pools stand in for weights. Only routing and workload matter here.
        if bits not in weights:
            _, shared = data.make_case(plan, bits)
            weights[bits] = (torch.eye(3840, 640, dtype=torch.bfloat16), *shared, plan.packed)
        else:
            plan.bind(*weights[bits])
        return measure(plan, x)
    finally:
        plan.release()


def sweep_length(mesh, tokens, weights):
    n = tokens // 32
    # Generate one input for all methods and both precisions. The identity router
    # selects the twelve random distinct IDs encoded by the test fixture.
    lc = LayerConfig(T=n)
    x = torch.zeros(32, lc.TX, lc.H, dtype=torch.bfloat16)
    gen = torch.Generator().manual_seed(211)
    scores = torch.linspace(1, 3, lc.K, dtype=x.dtype).expand(n, -1)
    for shard in x[:, :n]:
        shard[:, lc.nexp :] = torch.randn(n, lc.H - lc.nexp, generator=gen)
        ids = torch.rand(n, lc.nexp, generator=gen).topk(lc.K).indices
        shard.scatter_(1, ids, scores)
    device = ttnn.from_torch(
        x.flatten(0, 1),
        layout=ttnn.ROW_MAJOR_LAYOUT,
        dtype=ttnn.bfloat16,
        device=mesh,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
    )
    del x
    for bits in (4, 8):
        results = {}
        for method in METHODS:
            result = benchmark(mesh, device, n, bits, method, weights)
            if result is None:
                continue
            ms, mhz = result
            results[method] = ms
            print(f"PERF {tokens} BFP{bits} {method} {ms:.4f} ms {mhz or '-'} MHz", flush=True)
        best = min(results, key=results.get)
        latency = results[best]
        cells = [f"{results[m]:10.3f}" if m in results else f"{'-':>10}" for m in METHODS]
        yield f"{tokens:8} BFP{bits} {''.join(cells)} {best:>10} {latency:9.3f} {tokens / latency / 1000:9.3f}"


@pytest.mark.parametrize("mesh_device", [(8, 4)], indirect=True)
@pytest.mark.parametrize("device_params", [device_params()], indirect=True)
def test_uniform(mesh_device):
    lengths = [int(s) for s in os.environ["MOE_TOKENS"].split()] if "MOE_TOKENS" in os.environ else LENGTHS
    if not lengths or any(t % 32 or not 5120 <= t <= 1000000 for t in lengths):
        raise ValueError("MOE_TOKENS must be space-separated multiples of 32 from 5120 through 1000000")
    torch.set_num_threads(8)
    weights, rows = {}, []
    for tokens in lengths:
        for row in sweep_length(mesh_device, tokens, weights):
            rows.append(row)
            print("BEST", row, flush=True)
    print("\nFull layer replay (ms), uniform routing. Dash means outside the supported shape.")
    print("  Tokens Bits " + "".join(f"{m:>10}" for m in METHODS) + "     Winner   Best ms   Mtok/s")
    print("\n".join(rows), flush=True)
