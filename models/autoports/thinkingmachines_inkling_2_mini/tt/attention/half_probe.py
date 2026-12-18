# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Blackhole FP16-A source and FP32 destination GEMM checks on opaque 16-bit storage."""

import argparse

import torch

import ttnn

from ..layer import buffer, kernel, workers
from .packing import half_rhs


def samples():
    eye = torch.eye(32)
    steps = 1 + torch.arange(1024).reshape(32, 32) / 1024
    powers = torch.exp2(torch.arange(32).float() - 24)
    edge = powers[None, :] * steps
    edge[-1, -1] = 65504.0
    for x in (steps, edge):
        yield eye, x
        yield x, eye
    g = torch.Generator().manual_seed(1)
    for scale in (1, 512):
        for _ in range(8):
            yield tuple(torch.randn(32, 32, generator=g) * scale for _ in range(2))


def run(mesh, rounded_rhs):
    cases = list(samples())
    coords, cores = workers(len(cases))
    x = torch.stack([torch.stack(pair) for pair in cases]).half()
    if rounded_rhs:
        # Keep the whole representable e5m9 range, including its maximum.
        # Do not rely on the FPU dropping the LSB after original e5m10 rounding.
        y = torch.stack([pair[1] for pair in cases])
        x[:, 1] = half_rhs(y.clamp(-65472, 65472) / 512)
    a = ttnn.from_torch(
        x.view(torch.bfloat16), device=mesh, layout=ttnn.TILE_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)
    )
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape(list(x.shape)), ttnn.float32, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )
    cfg = ttnn.ComputeConfigDescriptor(
        fp32_dest_acc_en=True, math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False
    )
    program = ttnn.ProgramDescriptor(
        kernels=[
            kernel(
                "../attention/half_io.cpp",
                cores,
                [a, out],
                ttnn.WriterConfigDescriptor(),
                [(c, [a.buffer_address(), out.buffer_address(), i]) for i, c in enumerate(coords)],
            ),
            kernel("../attention/half_compute.cpp", cores, [], cfg),
        ],
        cbs=[buffer(cores, i, ttnn.bfloat16, 1) for i in (0, 1)] + [buffer(cores, 16, ttnn.float32, 2)],
        semaphores=[],
    )
    ttnn.generic_op([a, out], program)
    lhs, rhs = x.float().unbind(1)
    expected = torch.stack([lhs @ rhs, lhs @ rhs.mT], 1)
    bf_l, bf_r = lhs.bfloat16().float(), rhs.bfloat16().float()
    bf = torch.stack([bf_l @ bf_r, bf_l @ bf_r.mT], 1)
    for tensor in ttnn.get_device_tensors(out):
        got = ttnn.to_torch(tensor)
        error = (got - expected).abs()
        normal = expected[:4].abs() >= 2**-14
        print("mantissa", got[0, 0, 0, :8], "powers", got[2, 0, 0], "max", got[2, 0, -1, -1].item(), flush=True)
        print(
            "identity normal max error",
            error[:4][normal].max().item(),
            "subnormal nonzero",
            got[:4][~normal].count_nonzero().item(),
            flush=True,
        )
        relative = error[4:].norm(dim=(-1, -2)) / expected[4:].norm(dim=(-1, -2))
        bf_relative = (bf[4:] - expected[4:]).norm() / expected[4:].norm()
        print(
            "random GEMM relative error",
            relative.mean(0),
            relative.max().item(),
            "BF16 baseline",
            bf_relative.item(),
            flush=True,
        )
        assert torch.isfinite(got).all()
        assert got[:4][~normal].count_nonzero() == 0
        assert error[:4][normal].max() == 0
        assert relative.max() < 1e-4


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounded-rhs", action="store_true")
    args = parser.parse_args()
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 4), l1_small_size=24576, worker_l1_size=1368 * 1024)
    try:
        run(mesh, args.rounded_rhs)
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
