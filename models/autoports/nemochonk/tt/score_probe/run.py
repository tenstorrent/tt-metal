# SPDX-License-Identifier: Apache-2.0
"""Resident-key Q8 index scan. Compare real compute kernels, excluding key traffic and sorting."""
from pathlib import Path

import torch

import ttnn

from ..probe import traced_us
from ..terminal.head import compute

HERE = Path(__file__).resolve().parent


def tiled(x):
    r, c = x.shape
    return x.reshape(r // 32, 2, 16, c // 32, 2, 16).permute(0, 3, 1, 4, 2, 5).contiguous().flatten()


def plan(x, y, flags, pages):
    c = ttnn.CoreCoord(3, 4)
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(c, c)])

    def kernel(name, config, src=None):
        args = []
        if src is not None:
            args = ttnn.RuntimeArgs()
            args[c.x][c.y] = [src.buffer_address()]
        return ttnn.KernelDescriptor(
            kernel_source=str(HERE / name),
            core_ranges=grid,
            config=config,
            defines=[(f, "1") for f in ("OWN_QUERIES", "MAX_SCORES", *flags)],
            runtime_args=args,
            compile_time_args=[512, 96, 32, 0, 0, 0, 0, 0, 8, 4, 6, pages],
        )

    kernels = [
        kernel("math.cpp", compute()),
        kernel("refill.cpp", ttnn.ReaderConfigDescriptor(), x),
        kernel("drain.cpp", ttnn.WriterConfigDescriptor(), y),
    ]
    cbs = []
    for i, count in [(2, 4), (3, 4), (4, 1), (5, 16), (6, 16), (7, 4), (10, 8), (11, 8), (23, 8)]:
        fp = i == 7
        size = 4096 if fp else 2048
        fmt = ttnn.float32 if fp else ttnn.bfloat16
        cbs.append(
            ttnn.CBDescriptor(
                total_size=count * size,
                core_ranges=grid,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=j, data_format=fmt, page_size=size)
                    for j in ([7, 34] if fp else [i])
                ],
            )
        )
    return ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=[])


def run(mesh):
    def upload(t, dtype):
        return ttnn.from_torch(
            t.reshape(1, -1).repeat(8, 1),
            dtype=dtype,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            device=mesh,
        )

    g = torch.Generator().manual_seed(53)

    def rand(*shape):
        return torch.randn(*shape, generator=g).bfloat16()

    q = rand(32, 128)
    w = rand(32, 1)
    k = rand(128, 128)
    expected = ((q.float() @ k.float().T).relu() * w.float()).view(4, 8, 128).sum(0)
    baseline = None
    for flags in [
        (),
        ("PAIRED_SCORES",),
        ("FAST_TILES",),
        ("FAST_TILES", "PAIRED_SCORES"),
        ("TILED_INDEX_CACHE",),
        ("BLEND_AND_SCREEN",),
        ("PAIRED_SCORES", "BLEND_AND_SCREEN"),
        ("TILED_INDEX_CACHE", "BLEND_AND_SCREEN"),
    ]:
        keys = tiled(k) if "TILED_INDEX_CACHE" in flags else k.flatten()
        x = upload(torch.cat([q.flatten(), tiled(w.expand(32, 32)), keys]), ttnn.bfloat16)
        y = upload(torch.zeros(4096), ttnn.float32)
        elapsed = []
        for count in (32, 544):
            pd = plan(x, y, flags, count)
            time = traced_us(mesh, lambda: ttnn.generic_op([x, y], pd), group=1)
            elapsed.append(time)
            out = [
                ttnn.to_torch(t)[0].reshape(4, 2, 2, 16, 16).permute(1, 3, 0, 2, 4).reshape(32, 128).float()
                for t in ttnn.get_device_tensors(y)
            ]
            sample = out[0]
            assert len(out) == 4 and all(torch.equal(sample, t) for t in out)
            rel = float((expected - sample[:8]).norm() / expected.norm())
            print(
                "flags",
                flags,
                "pages",
                count,
                "us",
                time,
                "rel",
                rel,
                "scores",
                sample[0, :4].tolist(),
                "cpu",
                expected[0, :4].tolist(),
                flush=True,
            )
            assert rel < 0.003
            if baseline is None:
                baseline = sample.clone()
            assert torch.equal(sample, baseline)
        print(flags, "cycles per page", 1350 * (elapsed[1] - elapsed[0]) / 512, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 4), trace_region_size=64000000, l1_small_size=24576)
    try:
        run(mesh)
    finally:
        ttnn.close_mesh_device(mesh)
