# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Check FP32 TP transport including the measured Blackhole matmul alignment.

test_tp_partials independently checks the same inputs against exact-real
projection arithmetic. This diagnostic preserves both results.
"""

import argparse
import os
import statistics
import time
from unittest.mock import patch

import torch

import ttnn

from .collective import Collective, CollectivePool
from .layer import run, upload
from .prompt_projection import post
from .sampler import Sampler
from .test_prompt_projection import benchmark, shards
from .tp_alignment import eight_tap_partials


def probe(mesh, pool, width, taps, coefficients, down, *, packets=False):
    rows = max(width, 32)
    ring = Collective(mesh, min(width, 32), pool)
    values = torch.randint(-127, 128, (4, rows, 1024)).float()
    ideal, projected = eight_tap_partials(values[:, :, taps], coefficients)
    assert (projected != projected.bfloat16().float()).float().mean() > 0.85
    if not pool.fp32_partials:
        # A hardware BF16 pack rounds exactly halfway values away
        # from zero. Test the projection after each rank's pack.
        projected = ((projected.view(torch.int32) + 0x8000) & -0x10000).view(torch.float32)
    residual = torch.randint(-(2**18), 2**18, (rows, 2688)).float() / 1024
    skips = [residual, residual.bfloat16().float()]
    inputs = [upload(mesh, residual, dtype=dtype) for dtype in (ttnn.float32, ttnn.bfloat16)]
    signs = (1, -1)
    mixed = [upload(mesh, sign * values / 32, True) for sign in signs]
    outputs = [upload(mesh, torch.zeros_like(residual), dtype=ttnn.float32) for _ in signs]

    def step():
        for site in (0, 1):
            destination = outputs[site]
            if width >= 128:
                post(mesh, inputs[site], mixed[site], {"down": down}, destination, ring)
            else:
                run(
                    mesh,
                    width,
                    "POST_ONLY",
                    84,
                    inputs[site],
                    None,
                    mixed[site],
                    down,
                    destination,
                    collective=ring,
                    site=site,
                )

    def check():
        for sign, skip, output in zip(signs, skips, outputs, strict=True):
            got = shards(output)[:, :width]
            exact = (sign * ideal.sum(0) + skip)[:width]
            expected = (sign * projected.sum(0) + skip)[:width].expand(4, -1, -1)
            print(
                "width",
                width,
                "sign",
                sign,
                "all-real mismatches",
                int((got != exact).sum()),
                "max",
                float((got - exact).abs().max()),
                "vs aligned products",
                int((got != expected).sum()),
                "of",
                got.numel(),
                flush=True,
            )
            torch.testing.assert_close(got, expected, atol=0, rtol=0)

    step()
    check()
    label = "FP32" if pool.fp32_partials else "BF16"
    benchmark(mesh, step, f"two alternating {label} projections", width)
    check()

    if not packets or width > 16:
        return

    def verify(scale):
        for sign, skip, output in zip(signs, skips, outputs, strict=True):
            got = shards(output)[:, :width]
            expected = (scale * sign * projected.sum(0) + skip)[:width].expand(4, -1, -1)
            torch.testing.assert_close(got, expected, atol=0, rtol=0)

    modes = (0, 1, 0) if width <= 2 else (0, 2, 4, 0)
    rings, traces = [], []
    times = [[] for _ in modes]
    for mode in modes:
        with patch.dict(os.environ, CASCADE_TP_FP32_PACKETS=str(mode)):
            ring = Collective(mesh, width, pool)
        rings.append(ring)
        step()
        verify(1)
    try:
        for ring in rings:
            ttnn.synchronize_device(mesh)
            trace = ttnn.begin_trace_capture(mesh, cq_id=0)
            try:
                step()
            finally:
                ttnn.end_trace_capture(mesh, trace, cq_id=0)
            traces.append(trace)
        for r in range(12):
            for j in range(len(traces)):
                i = (r + j) % len(traces)
                ring = rings[i]
                # Before each timed run, reuse both sites with the
                # signs reversed. Detect stale outputs and inboxes.
                mixed.reverse()
                step()
                mixed.reverse()
                verify(-1)
                ttnn.synchronize_device(mesh)
                start = time.perf_counter()
                for _ in range(32):
                    ttnn.execute_trace(mesh, traces[i], cq_id=0, blocking=False)
                ttnn.synchronize_device(mesh)
                elapsed = (time.perf_counter() - start) * 1e6 / 64
                if r:
                    times[i].append(elapsed)
                verify(1)
    finally:
        for trace in traces:
            ttnn.release_trace(mesh, trace)
    for mode, t in zip(modes, times, strict=True):
        gain = statistics.median((a + b) / 2 - c for a, b, c in zip(times[0], times[-1], t, strict=True))
        print(
            "packet",
            width,
            "mode",
            mode,
            "us",
            round(statistics.median(t), 3),
            "gain",
            round(gain, 3),
            "samples",
            [round(x, 3) for x in t],
            flush=True,
        )


def exercise(mesh, bf16_control=False, packets=False):
    if bf16_control and packets:
        raise ValueError("Packet comparison uses FP32 partials")
    pool = CollectivePool(mesh, prompt_pairs=True, fp32_partials=not bf16_control)
    sampler = Sampler(mesh)
    print("L1", pool.buf.buffer_address(), sampler.recv.buffer_address(), flush=True)
    taps = [0, 1, 31, 125, 297, 553, 733, 1023]
    coefficients = torch.randint(-127, 128, (4, len(taps), 2688)).float()
    weights = torch.zeros(4, 1024, 2688)
    weights[:, taps, :] = coefficients / 32
    down = upload(mesh, weights, True)
    for width in (1, 16, 32, 128, 1024, 2, 4, 6, 8, 256, 512):
        probe(mesh, pool, width, taps, coefficients, down, packets=packets)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bf16-control", action="store_true", help="Use the original BF16 exchange and packing")
    parser.add_argument("--packets", action="store_true", help="Compare FP32 decode packet schedules")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(1243)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
        l1_small_size=24576,
        trace_region_size=16000000,
    )
    try:
        exercise(mesh, args.bf16_control, args.packets)
    finally:
        ttnn.close_mesh_device(mesh)
