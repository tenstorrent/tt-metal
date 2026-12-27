# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Localize a TP mismatch to projection, reduction or residual arithmetic."""

import torch

import ttnn

from .collective import Collective, CollectivePool
from .layer import run, upload
from .sampler import Sampler
from .test_prompt_projection import shards


def diagnose(mesh):
    pool = CollectivePool(mesh, prompt_pairs=True, fp32_partials=True)
    sampler = Sampler(mesh)
    print("L1", pool.buf.buffer_address(), sampler.recv.buffer_address(), flush=True)
    taps = [0, 1, 31, 125, 297, 553, 733, 1023]
    w = torch.randint(-127, 128, (4, len(taps), 2688)).float()
    a = torch.randint(-127, 128, (4, 32, 1024)).float()
    x = torch.randint(-(2**18), 2**18, (32, 2688)).float() / 1024
    weights = torch.zeros(4, 1024, 2688)
    weights[:, taps, :] = w / 32
    down = upload(mesh, weights, True)
    zero = torch.zeros_like(x)
    out = upload(mesh, zero, dtype=ttnn.float32)
    ring = Collective(mesh, 1, pool)
    records = {}

    def evaluate(name, values, residual=zero):
        skip = upload(mesh, residual, dtype=ttnn.float32)
        mixed = upload(mesh, values / 32, True)
        run(
            mesh,
            1,
            "POST_ONLY",
            84,
            skip,
            None,
            mixed,
            down,
            out,
            collective=ring,
            site=len(records) % 2,
        )
        y = shards(out)[:, 0].clone()
        expected = (values[:, 0, taps, None] * w).sum((0, 1)) / 1024 + residual[0]
        delta = y[0] - expected
        print(
            name,
            "inter-rank mismatch",
            int((y != y[0]).sum()),
            "vs FP32",
            int(torch.count_nonzero(delta)),
            "abs max",
            float(delta.abs().max()),
            flush=True,
        )
        records[name] = dict(y=y, expected=expected)
        return y[0]

    actual = evaluate("all", a, x)
    branch = evaluate("all_zero_skip", a)
    skip = evaluate("only_skip", torch.zeros_like(a), x)
    local = []
    for rank in range(4):
        values = torch.zeros_like(a)
        values[rank] = a[rank]
        local.append(evaluate(f"rank_{rank}", values))
        for j in range(len(taps)):
            single = torch.zeros_like(a)
            single[rank, :, taps[j]] = a[rank, :, taps[j]]
            evaluate(f"rank_{rank}_term_{j}", single)
            values[rank, :, taps[j]] = 0
            if j < 6:
                evaluate(f"rank_{rank}_suffix_{j + 1}", values)
    torch.save(dict(records=records, w=w, a=a[:, 0, taps], x=x[0]), "tp_terms.pt")
    for result in records.values():
        torch.testing.assert_close(result["y"], result["y"][0].expand_as(result["y"]), atol=0, rtol=0)
    torch.testing.assert_close(skip, x[0], atol=0, rtol=0)
    torch.testing.assert_close(branch, sum(local), atol=0, rtol=0)
    torch.testing.assert_close(actual, branch + skip, atol=0, rtol=0)
    print("All rank, skip and TP contributions exact", flush=True)
    torch.testing.assert_close(actual, records["all"]["expected"], atol=0, rtol=0)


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
        diagnose(mesh)
    finally:
        ttnn.close_mesh_device(mesh)
