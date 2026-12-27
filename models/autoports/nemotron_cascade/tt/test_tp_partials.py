# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Check the fused FP32 TP projection and residual against exact integers."""

import torch

import ttnn

from .collective import Collective, CollectivePool
from .layer import run, upload
from .prompt_projection import post
from .sampler import Sampler
from .test_prompt_projection import benchmark, shards


def probe(mesh, pool, batch, taps, coefficients, down):
    grouped = batch >= 128
    rows = max(batch, 32)
    ring = Collective(mesh, 32 if grouped else batch, pool)
    values = torch.randint(-127, 128, (4, rows, 1024)).float()
    # Eight nonzero products per partial. All four partials, the
    # residual and all intermediate sums are exact in binary32.
    partials = values[:, :, taps] @ coefficients / 1024
    assert (partials != partials.bfloat16().float()).float().mean() > 0.85
    residual = torch.randint(-(2**18), 2**18, (rows, 2688)).float() / 1024
    expected = [partials.sum(0) + residual, -partials.sum(0) + residual.bfloat16().float()]
    inputs = [upload(mesh, residual, dtype=dtype) for dtype in (ttnn.float32, ttnn.bfloat16)]
    mixed = [upload(mesh, s * values / 32, True) for s in (1, -1)]
    output = [upload(mesh, torch.zeros_like(residual), dtype=ttnn.float32) for _ in range(2)]

    def step():
        for site in (0, 1):
            if grouped:
                post(mesh, inputs[site], mixed[site], {"down": down}, output[site], ring)
            else:
                run(
                    mesh,
                    batch,
                    "POST_ONLY",
                    84,
                    inputs[site],
                    None,
                    mixed[site],
                    down,
                    output[site],
                    collective=ring,
                    site=site,
                )

    def check():
        for got, want in zip(output, expected, strict=True):
            reference = want[:batch].expand(4, -1, -1)
            torch.testing.assert_close(shards(got)[:, :batch], reference, atol=0, rtol=0)

    print("TP FP32 active rows", batch, flush=True)
    step()
    check()
    benchmark(mesh, step, "two alternating projections", batch)
    check()
    print("exact active outputs", batch * 2688 * 4 * 2, flush=True)


def exercise(mesh):
    pool = CollectivePool(mesh, prompt_pairs=True, fp32_partials=True)
    sampler = Sampler(mesh)
    print("L1", pool.buf.buffer_address(), sampler.recv.buffer_address(), flush=True)
    taps = [0, 1, 31, 125, 297, 553, 733, 1023]
    coefficients = torch.randint(-127, 128, (4, len(taps), 2688)).float()
    weights = torch.zeros(4, 1024, 2688)
    weights[:, taps, :] = coefficients / 32
    down = upload(mesh, weights, True)
    for batch in (1, 16, 32, 128, 1024, 2, 4, 6, 8, 256, 512):
        probe(mesh, pool, batch, taps, coefficients, down)


if __name__ == "__main__":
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
        exercise(mesh)
    finally:
        ttnn.close_mesh_device(mesh)
