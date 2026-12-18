# SPDX-License-Identifier: Apache-2.0
"""Isolate concurrent W1 and W2 streams at the physical B1 expert placement."""

from pathlib import Path

import torch

import ttnn

from ..tt.moe import EXPERT, LATENT, Workers, placement
from ..tt.probe import traced_us
from ..tt.terminal.head import compute
from .descriptor import bridge
from .inputs import inputs

HERE = Path(__file__).resolve().parent


def launch(mesh, mode, x, w, y):
    kernels = []
    cbs = []
    groups = placement(mesh, 31)
    for role, k, n in ((EXPERT, 24, 4), (LATENT, 32, 3)):
        owner = Workers(mesh, role, groups[role])
        assert len(owner.workers) == n * 8
        grid = owner.cores
        cb = owner._cb
        cbs.extend(
            [
                cb(0, ttnn.bfloat16, 64, k, tiny=True),
                cb(16, ttnn.bfloat16, 64, 10, tiny=True),
                cb(1, ttnn.bfloat4_b if mode else ttnn.bfloat8_b, 576 if mode else 1088, 10 * k),
            ]
        )
        if mode:
            cbs.append(
                ttnn.CBDescriptor(total_size=320 * 10 * k, core_ranges=grid, format_descriptors=[bridge().bfp2(2)])
            )
        rd, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for slot, c in enumerate(owner.workers):
            bank, lane = divmod(slot, n)
            rd[c.x][c.y] = [bank, (0 if k == 24 else 96) + lane * k, x.buffer_address(), w.buffer_address()]
            wr[c.x][c.y] = [bank, (0 if k == 24 else 4) + lane, y.buffer_address()]
        for name, rt, config in (
            ("pull.cpp", rd, ttnn.ReaderConfigDescriptor()),
            ("write.cpp", wr, ttnn.WriterConfigDescriptor()),
            ("dot.cpp", [], compute()),
        ):
            kernels.append(
                ttnn.KernelDescriptor(
                    kernel_source=str(HERE / name),
                    core_ranges=grid,
                    compile_time_args=[k, mode],
                    runtime_args=rt,
                    config=config,
                )
            )
    pd = ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=[])
    return traced_us(mesh, lambda: ttnn.generic_op([x, w, y], pd), group=8)


def test(mesh, data):
    def put(t, dtype=ttnn.bfloat16):
        return ttnn.from_torch(
            t, device=mesh, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )

    host, raw, dual, expected = data
    x = put(host)
    baseline = None
    for mode in (0, 1, 2):
        w = put(dual if mode else raw, ttnn.uint32)
        y = put(torch.zeros(8, 2240, dtype=torch.bfloat16))
        us = launch(mesh, mode, x, w, y)
        tensors = [ttnn.to_torch(t).reshape_as(expected).float() for t in ttnn.get_device_tensors(y)]
        assert len(tensors) == 4 and all(torch.equal(tensors[0], z) for z in tensors)
        out = tensors[0]
        rel = (out - expected).norm() / expected.norm()
        pcc = torch.corrcoef(torch.stack([out.flatten(), expected.flatten()]))[0, 1]
        if baseline is None:
            baseline = out
        print(
            "mode",
            mode,
            "us",
            us,
            "floor",
            w.volume() * 4 / 512000,
            "relative",
            float(rel),
            "pcc",
            float(pcc),
            "BF16 differences",
            int((out != baseline).sum()),
            "sample",
            out.flatten()[:8],
            "expected",
            expected.flatten()[:8],
            flush=True,
        )
        assert rel < 0.004 and pcc > 0.99999


if __name__ == "__main__":
    data = inputs()
    bridge()
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 4), trace_region_size=64000000, l1_small_size=24576)
    try:
        test(mesh, data)
    finally:
        ttnn.close_mesh_device(mesh)
