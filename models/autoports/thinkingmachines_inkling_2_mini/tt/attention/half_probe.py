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


def blocks():
    # Isolate a single group of eight products from the accumulation
    # across groups. Test both normal and signed residual operands.
    gen = torch.Generator().manual_seed(73)
    for k in (8, 32):
        for _ in range(4):
            a, b = torch.randn(2, 32, 32, generator=gen) * 512
            a[:, k:] = 0
            ah = a.half().float()
            bh = half_rhs(b / 512).float()
            al = (a - ah).masked_fill((a - ah).abs() < 2**-14, 0).half().float()
            bl = half_rhs((b - bh) / 512).float()
            yield (ah, bh), (al, bh), (ah, bl), (al, bl)


def gemms(mesh, x, planes):
    coords, cores = workers(len(x))
    a = ttnn.from_torch(
        x.view(torch.bfloat16), device=mesh, layout=ttnn.TILE_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)
    )
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape(list(x.shape)), ttnn.float32, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )
    cfg = ttnn.ComputeConfigDescriptor(
        fp32_dest_acc_en=True, math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False
    )
    if planes:
        cfg.enable_trisc2_rvv = True
    program = ttnn.ProgramDescriptor(
        kernels=[
            kernel(
                "../attention/half_io.cpp",
                cores,
                [a, out],
                ttnn.WriterConfigDescriptor(),
                [(c, [a.buffer_address(), out.buffer_address(), i]) for i, c in enumerate(coords)],
            ),
            kernel(
                "../attention/half_compute.cpp", cores, [], cfg, defines=[("INK_HALF_PLANES", "1")] if planes else []
            ),
        ],
        cbs=[buffer(cores, i, ttnn.bfloat16, 1) for i in (0, 1)]
        + [buffer(cores, 16, ttnn.float32, 2)]
        + ([buffer(cores, 59, ttnn.bfloat16, 8)] if planes else []),
        semaphores=[],
    )
    ttnn.generic_op([a, out], program)
    return out


def rhs_lsb(mesh):
    """Toggle the spare bit of every finite signed normal E5M9 word."""
    words = torch.arange(0x0400, 0x7C00, 2, dtype=torch.int32)
    words = torch.cat((words, words | 0x8000)).short().reshape(30, 32, 32)
    generator = torch.Generator().manual_seed(942)
    dense = torch.randn(30, 32, 32, generator=generator).half()
    mismatches = []
    for planes in (False, True):
        for identity in (True, False):
            left = torch.eye(32).half().expand_as(dense) if identity else dense
            right = torch.stack((words, words | 1), dim=1).view(torch.float16)
            x = torch.stack((left[:, None].expand_as(right), right), dim=2).reshape(-1, 2, 32, 32)
            result = gemms(mesh, x, planes)
            for rank, tensor in enumerate(ttnn.get_device_tensors(result)):
                y = ttnn.to_torch(tensor)
                even, odd = y[::2], y[1::2]
                assert torch.isfinite(y).all()
                if identity:
                    rhs = words.view(torch.float16).float()
                    torch.testing.assert_close(even, torch.stack((rhs, rhs.mT), dim=1), rtol=0, atol=0)
                counts = (even != odd).sum((0, 2, 3)).tolist()
                print("RHS LSB", rank, "planes", planes, "identity", identity, "different PV,QK", counts, flush=True)
                if any(counts):
                    mismatches.append((rank, planes, identity, counts))
    if mismatches:
        raise AssertionError(mismatches)


def run(mesh, rounded_rhs, per_block=False, *, planes=False):
    cases = list(samples())
    offset = len(cases)
    if per_block:
        for terms in blocks():
            cases.extend(terms)
    x = torch.stack([torch.stack(pair) for pair in cases]).half()
    if rounded_rhs:
        # Keep the whole representable e5m9 range, including its maximum.
        # Do not rely on the FPU dropping the LSB after original e5m10 rounding.
        y = torch.stack([pair[1] for pair in cases])
        x[:, 1] = half_rhs(y.clamp(-65472, 65472) / 512)
    out = gemms(mesh, x, planes)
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
        if per_block:
            for index, k in enumerate((8, 32)):
                group = slice(offset + 16 * index, offset + 16 * index + 16)
                ref = expected[group].reshape(4, 4, 2, 32, 32)
                y = got[group].reshape_as(ref)
                dims = (0, 3, 4)
                scale = torch.linalg.vector_norm(ref, dim=dims)
                diff = torch.linalg.vector_norm(y - ref, dim=dims) / scale
                gain = ((y - ref) * ref).sum(dim=dims) / scale.square()
                print(
                    "group",
                    k,
                    "relative QK and PV by operand pair",
                    diff.tolist(),
                    "gain minus one",
                    gain.tolist(),
                    flush=True,
                )
        assert torch.isfinite(got).all()
        assert got[:4][~normal].count_nonzero() == 0
        assert error[:4][normal].max() == 0
        assert relative.max() < 1e-4


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounded-rhs", action="store_true")
    parser.add_argument("--blocks", action="store_true")
    parser.add_argument("--planes", action="store_true")
    parser.add_argument("--verify-aligned", action="store_true")
    parser.add_argument("--rhs-lsb", action="store_true")
    args = parser.parse_args()
    if args.blocks and not args.rounded_rhs:
        parser.error("--blocks requires --rounded-rhs")
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 4), l1_small_size=24576, worker_l1_size=1368 * 1024)
    try:
        run(mesh, args.rounded_rhs, args.blocks, planes=args.planes)
        if args.rhs_lsb:
            rhs_lsb(mesh)
        if args.verify_aligned:
            from .rounding import run as verify

            verify(mesh, half=True, aligned=True)
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
