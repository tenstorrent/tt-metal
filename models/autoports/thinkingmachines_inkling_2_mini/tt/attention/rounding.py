# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Check exact TRISC2 rounding in the context and optional scaled FP16 paths."""

import argparse

import torch

from .packing import half_rhs

WORKERS = 72


def samples():
    """All low words plus signs, ties, their neighbors and the known rank-3 Q tie."""
    g = torch.Generator().manual_seed(941)
    bits = torch.randint(0x3C000000, 0x41000000, (WORKERS, 1024), generator=g, dtype=torch.int32)
    q = torch.tensor([0x3E2F9000, 0x3E2FB000, 0x3E2FA000, 0x3E2FE000, 0x3E2E8000, 0x3E2F8000], dtype=torch.int32)
    ties = (q[:, None] + torch.arange(-1, 2, dtype=torch.int32)).flatten()
    width = len(ties)
    bits[:, :width] = ties
    bits[:, width : 2 * width] = ties | -(1 << 31)
    tail = bits[:, 2 * width :].contiguous().flatten()
    low = torch.arange(65536, dtype=torch.int32)
    tail[:65536] = (tail[:65536] & -65536) | low
    bits[:, 2 * width :] = tail.reshape(WORKERS, -1)
    return bits.view(torch.float32).reshape(WORKERS, 32, 32)


def golden(x, half):
    if half:
        high = (x * 512).half()
        low = half_rhs(x)
    else:
        high = x.bfloat16()
        low = (x - high.float()).bfloat16()
    return torch.stack((high.view(torch.int16), low.view(torch.int16)), -1)


def decode(bits):
    return torch.stack(((bits >> 16).short(), bits.short()), -1)


def run(mesh, half, *, aligned=False):
    import ttnn

    from ..layer import buffer, kernel, workers

    coords, cores = workers(WORKERS)
    x = samples()
    a = ttnn.from_torch(
        x, dtype=ttnn.float32, device=mesh, layout=ttnn.TILE_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)
    )
    b = ttnn.allocate_tensor_on_device(
        ttnn.Shape(list(x.shape)), ttnn.float32, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )
    cfg = ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=True)
    cfg.enable_trisc2_rvv = True
    expected = golden(x, half)
    for native in (False, True):
        flags = ["INKLING_LOW_WO", "INKLING_FP16_KV"]
        if half:
            flags.append("INK_CHECK_HALF")
        if native:
            flags.append("INK_HALF_RNE" if half else "INK_CONTEXT_RNE")
            if aligned:
                flags.append("INK_ALIGNED_HALF_RNE")
        print("flags", flags, flush=True)
        program = ttnn.ProgramDescriptor(
            kernels=[
                kernel(
                    "vector_io.cpp",
                    cores,
                    [a],
                    ttnn.WriterConfigDescriptor(),
                    [(c, [a.buffer_address(), b.buffer_address(), i]) for i, c in enumerate(coords)],
                ),
                kernel("../attention/rounding.cpp", cores, [], cfg, defines=[(flag, "1") for flag in flags]),
            ],
            cbs=[buffer(cores, i, ttnn.float32, 1) for i in (0, 16)],
            semaphores=[],
        )
        ttnn.generic_op([a, b], program)
        errors = []
        for rank, t in enumerate(ttnn.get_device_tensors(b)):
            actual = decode(ttnn.to_torch(t).view(torch.int32))
            for channel, name in enumerate(("Q", "KV") if half else ("high", "low")):
                mismatch = actual[..., channel] != expected[..., channel]
                print("rank", rank, name, "different words", int(mismatch.sum()), flush=True)
                for index in mismatch.nonzero()[:3]:
                    src = tuple(index.tolist())
                    dst = (*src, channel)
                    print(
                        "sample",
                        src,
                        "input",
                        hex(int(x.view(torch.int32)[src]) & 0xFFFFFFFF),
                        "expected",
                        hex(int(expected[dst]) & 0xFFFF),
                        "actual",
                        hex(int(actual[dst]) & 0xFFFF),
                        flush=True,
                    )
            try:
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            except AssertionError as exc:
                errors.append((rank, str(exc)))
        if errors:
            raise AssertionError(errors)


if __name__ == "__main__":
    import ttnn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--half", action="store_true")
    parser.add_argument("--aligned", action="store_true")
    args = parser.parse_args()
    if args.aligned and not args.half:
        parser.error("--aligned requires --half")
    torch.set_num_threads(1)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 4), l1_small_size=24576, worker_l1_size=1368 * 1024)
    try:
        run(mesh, args.half, aligned=args.aligned)
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
