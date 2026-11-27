# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Isolated Q matmul bench: q (Rb x C) = qr (Rb x Kt) @ wq_b (Kt x C) per core, inputs resident in L1 as transport
K-blocks of kb tiles, output bf8. Variants in VARIANTS; kernels in ./kernels."""

from pathlib import Path

import importlib

torch = importlib.import_module("torch")  # ttnn forbids a global torch import (pre-commit)
import ttnn

KDIR = Path(__file__).parent / "kernels"
TILE = 32
CB_QR, CB_WQB, CB_INTERM, CB_OUT = 0, 1, 24, 16

# name -> dict(mode, G (transport blocks per compute group), row_mop, kstep, max_rt, fp32)
VARIANTS = {
    "stub": dict(mode="stub"),
    "helper": dict(mode="helper"),
    "helper_interm": dict(mode="helper_interm"),
    "raw_g1": dict(mode="raw", G=1, row_mop=0, kstep=0, max_rt=1),
    "raw_g1_reconf": dict(mode="raw", G=1, row_mop=0, kstep=0, max_rt=1, defines=[("QMM_PACK_RECONFIG_PER_ROW", "1")]),
    "k_g1": dict(mode="raw", G=1, row_mop=0, kstep=1, max_rt=1),
    "km_g1": dict(mode="raw", G=1, row_mop=1, kstep=1, max_rt=1),
    "kmc_g1": dict(mode="raw", G=1, row_mop=1, kstep=1, max_rt=1, defines=[("QMM_CONVERT", "1")]),
    "kmc_g2": dict(mode="raw", G=2, row_mop=1, kstep=1, max_rt=1, defines=[("QMM_CONVERT", "1")]),
    "km_g2": dict(mode="raw", G=2, row_mop=1, kstep=1, max_rt=1),
    "km_g3": dict(mode="raw", G=3, row_mop=1, kstep=1, max_rt=1),
    "km_g4": dict(mode="raw", G=4, row_mop=1, kstep=1, max_rt=1),
    "km_g6": dict(mode="raw", G=6, row_mop=1, kstep=1, max_rt=1),
    "km_gall": dict(mode="raw", G=0, row_mop=1, kstep=1, max_rt=1),
    "k_g3": dict(mode="raw", G=3, row_mop=0, kstep=1, max_rt=1),
    "raw_g3": dict(mode="raw", G=3, row_mop=0, kstep=0, max_rt=1),
    "kmp_g1": dict(mode="raw", G=1, row_mop=1, kstep=1, max_rt=2),
    "kmp_g3": dict(mode="raw", G=3, row_mop=1, kstep=1, max_rt=2),
    "helper_bf16dest": dict(mode="helper", fp32=False),
    "km_g3_bf16dest": dict(mode="raw", G=3, row_mop=1, kstep=1, max_rt=1, fp32=False),
}


def _grid(ncores):
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(ncores - 1, 0))])


def _sharded(h_tiles, w_tiles, ncores):
    return ttnn.create_sharded_memory_config(
        shape=(h_tiles * TILE, w_tiles * TILE),
        core_grid=_grid(ncores),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )


QR_L1_BUDGET = 640 * 1024


def resident_blocks(Rb, Kt, kb):
    """qr K-blocks kept resident (the CB wraps over them; block b holds qr block b mod D): all when they fit."""
    nkb = Kt // kb
    if Rb * Kt * 2048 <= QR_L1_BUDGET:
        return nkb
    return next(d for d in (4, 2, 1) if nkb % d == 0 and Rb * kb * d * 2048 <= QR_L1_BUDGET)


def make_inputs(device, *, Rb, Kt, C, kb, ncores, wdtype=ttnn.bfloat8_b, seed=0):
    """Per core: qr (Rb x Kt tiles, bf16) laid out block-major as the op's cb_qr_block receives it (block b =
    qr[:, b*kb : (b+1)*kb], Rb x kb row-major), wq_b (Kt x C tiles) row-major. Returns tt tensors + the
    device-rounded torch operands for the reference."""
    g = torch.Generator().manual_seed(seed)
    nkb = Kt // kb
    D = resident_blocks(Rb, Kt, kb)
    qr = torch.randn(ncores, Rb * TILE, D * kb * TILE, generator=g).repeat(1, 1, nkb // D)
    wqb = torch.randn(ncores, Kt * TILE, C * TILE, generator=g) * 0.02
    blocks = torch.cat(
        [torch.cat([qr[c, :, b * kb * TILE : (b + 1) * kb * TILE] for b in range(D)], 0) for c in range(ncores)], 0
    )
    tt_qr = ttnn.from_torch(
        blocks,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=_sharded(D * Rb, kb, ncores),
    )
    tt_wqb = ttnn.from_torch(
        wqb.reshape(ncores * Kt * TILE, C * TILE),
        dtype=wdtype,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=_sharded(Kt, C, ncores),
    )
    qr_r = qr.to(torch.bfloat16).float()
    wqb_r = ttnn.to_torch(tt_wqb).float().reshape(ncores, Kt * TILE, C * TILE)
    return tt_qr, tt_wqb, qr_r, wqb_r


def alloc_out(device, *, Rb, C, ncores):
    return ttnn.allocate_tensor_on_device(
        ttnn.Shape([ncores * Rb * TILE, C * TILE]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, device, _sharded(Rb, C, ncores)
    )


def descriptor(tt_qr, tt_wqb, tt_out, *, variant, Rb, Kt, C, kb, ncores, iters=1, fidelity=ttnn.MathFidelity.HiFi2):
    v = dict(VARIANTS[variant])
    nkb = Kt // kb
    fp32 = v.get("fp32", True)
    dest = 4 if fp32 else 8
    sb_w = max(d for d in range(1, C + 1) if C % d == 0 and d <= dest)
    sb_h = max(d for d in range(1, Rb + 1) if Rb % d == 0 and d <= max(1, dest // sb_w))
    G = v.get("G", 1) or nkb
    assert nkb % G == 0, f"G={G} must divide nkb={nkb}"
    max_rt = v.get("max_rt", 1)
    if max_rt * C > dest:
        max_rt = 1
    assert C <= dest
    crs = _grid(ncores)
    defines = {
        "stub": [("QMM_STUB", "1")],
        "helper": [("QMM_HELPER", "1")],
        "helper_interm": [("QMM_HELPER_INTERM", "1")],
        "raw": [],
    }[v["mode"]] + v.get("defines", [])
    interm_dt = ttnn.float32 if fp32 else ttnn.bfloat16
    cbs = [
        ttnn.cb_descriptor_from_sharded_tensor(CB_QR, tt_qr),
        ttnn.cb_descriptor_from_sharded_tensor(CB_WQB, tt_wqb),
        ttnn.cb_descriptor_from_sharded_tensor(CB_OUT, tt_out),
        ttnn.CBDescriptor(
            total_size=Rb * C * ttnn.tile_size(interm_dt),
            core_ranges=crs,
            format_descriptors=[
                ttnn.CBFormatDescriptor(
                    buffer_index=CB_INTERM, data_format=interm_dt, page_size=ttnn.tile_size(interm_dt)
                )
            ],
        ),
    ]
    reader = ttnn.KernelDescriptor(
        kernel_source=str(KDIR / "reader.cpp"),
        core_ranges=crs,
        compile_time_args=[CB_QR, CB_WQB, Rb, C, kb, nkb, iters],
        config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KDIR / "writer.cpp"),
        core_ranges=crs,
        compile_time_args=[CB_OUT, Rb * C, iters],
        config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KDIR / "compute.cpp"),
        core_ranges=crs,
        compile_time_args=[
            CB_QR,
            CB_WQB,
            CB_INTERM,
            CB_OUT,
            Rb,
            C,
            kb,
            nkb,
            sb_h,
            sb_w,
            G,
            v.get("row_mop", 0),
            v.get("kstep", 0),
            max_rt,
            iters,
        ],
        defines=defines,
        config=ttnn.ComputeConfigDescriptor(math_fidelity=fidelity, fp32_dest_acc_en=fp32, math_approx_mode=False),
    )
    return ttnn.ProgramDescriptor(kernels=[reader, compute, writer], semaphores=[], cbs=cbs)


def out_rowmajor(tt_out, *, variant, Rb, C, ncores):
    """Every raw variant packs row-major; the helper packs subblock-major (row-major when sb_w == C)."""
    out = ttnn.to_torch(tt_out).float().reshape(ncores, Rb * TILE, C * TILE)
    v = VARIANTS[variant]
    if v["mode"] == "helper":
        fp32 = v.get("fp32", True)
        dest = 4 if fp32 else 8
        sb_w = max(d for d in range(1, C + 1) if C % d == 0 and d <= dest)
        sb_h = max(d for d in range(1, Rb + 1) if Rb % d == 0 and d <= max(1, dest // sb_w))
        if (sb_h, sb_w) != (1, C):
            t = out.reshape(ncores, Rb, TILE, C, TILE).permute(0, 1, 3, 2, 4).reshape(ncores, Rb * C, TILE, TILE)
            fixed = torch.empty_like(t)
            n_sb = C // sb_w
            for idx in range(Rb * C):
                sb, i = divmod(idx, sb_h * sb_w)
                r = (sb // n_sb) * sb_h + i // sb_w
                c = (sb % n_sb) * sb_w + i % sb_w
                fixed[:, r * C + c] = t[:, idx]
            out = fixed.reshape(ncores, Rb, C, TILE, TILE).permute(0, 1, 3, 2, 4).reshape(ncores, Rb * TILE, C * TILE)
    return out
