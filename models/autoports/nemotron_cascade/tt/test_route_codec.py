# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Apply the fused routing decoder to every reachable coefficient code."""

from pathlib import Path

import torch

import ttnn

from .layer import upload


def check(mesh, mode):
    n = torch.arange(65536, dtype=torch.int32)
    if mode == 2:
        expected = torch.where(
            n >= 32768,
            n - 16512,
            torch.where(
                n >= 23936, (n - 11904) * 8, torch.where(n >= 12032, (n + 128) * 4, (n - 128).clamp_min(0) * 2)
            ),
        )
        valid = (n == 0) | ((128 <= n) & (n <= 8320)) | ((12032 <= n) & (n <= 32384)) | ((32896 <= n) & (n <= 65152))
    else:
        expected = torch.where(n >= 32768, (n - 32896) * 2, (n - 8064).clamp_min(0) * 8)
        valid = (n == 0) | ((16128 <= n) & (n <= 28544)) | ((32896 <= n) & (n <= 65152))
    raw = n.masked_fill(~valid, 0).to(torch.uint16).view(torch.bfloat16)
    inp = upload(mesh, raw[:, None].expand(-1, 32))
    out = upload(mesh, torch.zeros(len(n), 32), dtype=ttnn.float32)
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 7))])
    cbs = []
    for index, size, dtype in ((0, 2048, ttnn.bfloat16), (6, 4096, ttnn.float32)):
        fmt = ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=size)
        cbs.append(ttnn.CBDescriptor(total_size=size * 2, core_ranges=cores, format_descriptors=[fmt]))
    args = ttnn.RuntimeArgs()
    for i in range(64):
        args[i % 8][i // 8] = [32 * i, inp.buffer_address(), out.buffer_address()]
    cfg = {
        "ROUTE_READER": ttnn.DataMovementConfigDescriptor(
            processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1
        ),
        "ROUTE_WRITER": ttnn.DataMovementConfigDescriptor(
            processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0
        ),
        "ROUTE_MATH": ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
        ),
    }
    src = str(Path(__file__).parent / "kernels/route_probe.cpp")
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=src,
            core_ranges=cores,
            runtime_args=args,
            defines=[(k, "1"), ("ROUTE_FINE", str(mode))],
            config=v,
        )
        for k, v in cfg.items()
    ]
    ttnn.generic_op([inp, out], ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=[]))
    for r, shard in enumerate(ttnn.get_device_tensors(out)):
        result = ttnn.to_torch(shard).reshape(-1, 32)[:, 0].float() * 65536
        bad = ((result != expected) & valid).nonzero().flatten()
        print(
            "route check",
            mode,
            r,
            int(valid.sum()),
            "bad",
            len(bad),
            [(i, int(expected[i]), float(result[i])) for i in bad[:10].tolist()],
            flush=True,
        )
        torch.testing.assert_close(result[valid], expected[valid].float(), atol=0, rtol=0)


if __name__ == "__main__":
    torch.set_num_threads(2)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    device = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 4), l1_small_size=24576, trace_region_size=16000000)
    try:
        check(device, 1)
        check(device, 2)
    finally:
        ttnn.close_mesh_device(device)
