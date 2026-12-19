# SPDX-License-Identifier: Apache-2.0
"""Test Blackhole pack and convolution input separately on the fused GDP path's formats."""

import argparse
from pathlib import Path

import torch

import ttnn

from ..tt.probe import traced_us
from ..tt.terminal.head import compute
from .descriptor import bridge


def operands():
    g = torch.Generator().manual_seed(537)
    x, y, t = torch.randn((3, 8, 1024), generator=g).bfloat16().float()
    x[:, :64] = (1 + torch.arange(64) / 128) * 2.0 ** torch.arange(-10, 6).repeat(4)
    y[:, :64] = 1
    t[:, :64] = 0.5
    # Use normal binary16 values throughout. A separate block carries
    # zeros, unit gates, and the smallest positive normal.
    x = torch.where(x.abs() < 0.01, 0.0, x)
    y = torch.where(y.abs() < 0.01, 0.0, y)
    t = torch.where(t.abs() < 0.01, 0.0, t)
    x[:, :5] = torch.tensor([0.0, 1.0, -1.0, 2**-14, -(2**-14)])
    return x, y, t


def put(mesh, tensor):
    words = tensor.contiguous().view(torch.int32)
    return ttnn.from_torch(
        words, device=mesh, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )


def run(mesh, mode, *, tiny=False, product=0):
    x, y, t = operands()
    if tiny:
        # The smallest measured tap after scaling by 32768 is 400 binary16 ulps.
        magnitudes = torch.tensor([i * 2.0**-24 for i in (1, 2, 128, 256, 400, 512, 1020, 1024)])
        x[:] = torch.cat([magnitudes, -magnitudes]).repeat(64)
        y.fill_(1)
        t.fill_(1)
    dtype = torch.float16 if mode else torch.bfloat16
    z = x * y
    ref = z.to(dtype)
    terms = [x.bfloat16(), y.bfloat16(), ref, t.to(dtype)]
    source = put(mesh, torch.cat([u.view(torch.int16) for u in terms], 1))
    output = put(mesh, torch.zeros(8, 2560, dtype=torch.int32))
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 0))])
    cbs = []
    for i in (0, 1, 2, 3, 16, 17):
        size = 4096 if i == 17 else 2048
        if mode and i in (2, 3, 16):
            f = bridge().raw16(i, size)
        else:
            f = ttnn.CBFormatDescriptor(
                buffer_index=i, data_format=ttnn.float32 if i == 17 else ttnn.bfloat16, page_size=size
            )
        cbs.append(ttnn.CBDescriptor(total_size=size * (2 if i == 17 else 1), core_ranges=grid, format_descriptors=[f]))
    kernels = []
    for name, config, tensor in (
        ("read", ttnn.ReaderConfigDescriptor(), source),
        ("write", ttnn.WriterConfigDescriptor(), output),
        ("math", compute(), None),
    ):
        args = []
        if tensor is not None:
            args = ttnn.RuntimeArgs()
            for bank in range(8):
                args[bank][0] = [bank, tensor.buffer_address()]
        kernels.append(
            ttnn.KernelDescriptor(
                kernel_source=str(Path(__file__).with_name(f"half_{name}.cpp")),
                core_ranges=grid,
                compile_time_args=[mode, product],
                runtime_args=args,
                config=config,
            )
        )
    pd = ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=[])
    print("testing", mode, "tiny" if tiny else "normal", flush=True)
    us = traced_us(mesh, lambda: ttnn.generic_op([source, output], pd), group=4)
    outs = [ttnn.to_torch(a).int().reshape(8, 2560) for a in ttnn.get_device_tensors(output)]
    assert len(outs) == 4 and all(torch.equal(a, outs[0]) for a in outs)
    packed = outs[0][:, :512].contiguous().view(dtype)
    given, loop = outs[0][:, 512:].contiguous().view(torch.float32).chunk(2, dim=1)
    good = True
    for tag, a, b in (
        ("pack", packed.float(), ref.float()),
        ("unpack", given, ref.float() * t),
        ("roundtrip", loop, ref.float() * t),
    ):
        if tiny:
            assert torch.isfinite(a).all()
            print(mode, tag, "subnormal errors", (a != b).sum(0)[:8].tolist(), "of eight", flush=True)
        changes = (a != b).sum().item()
        good &= not changes
        print(
            mode,
            tag,
            us,
            changes,
            "rel",
            float((a - b).norm() / b.norm()),
            "sample",
            a[0, :7].tolist(),
            "expected",
            b[0, :7].tolist(),
            flush=True,
        )
    return good


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    kinds = ("hardware", "reverse", "sfpu")
    parser.add_argument(
        "--product", choices=kinds, default=kinds[0], help="Hardware or RNE pack with reversed FPU or SFPU convolution"
    )
    product = kinds.index(parser.parse_args().product)
    print("half probe product", kinds[product], flush=True)
    torch.set_num_threads(1)
    bridge()
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 4), trace_region_size=64000000, l1_small_size=24576)
    try:
        baseline, native, explicit = [run(mesh, mode, product=product) for mode in range(3)]
        tiny = [run(mesh, mode, tiny=True, product=product) for mode in range(3)]
        print("subnormal controls and candidates", tiny, flush=True)
        assert tiny[0]
    finally:
        ttnn.close_mesh_device(mesh)
    assert baseline and (native or explicit), (baseline, native, explicit)
